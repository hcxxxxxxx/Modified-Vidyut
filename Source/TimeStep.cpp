#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_VisMF.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_BoxIterator.H>
#include <Prob.H>
#include <Vidyut.H>
#include <Chemistry.H>
#include <UserFunctions.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

namespace
{
struct MueneDumpConfig
{
    bool enabled = false;
    amrex::Real threshold = 1.0e18;
    int max_records_per_step = 2;
    std::string file = "muene_extrema.log";
    bool append_rank_suffix = true;
};

struct MueneDumpRecord
{
    amrex::IntVect cell;
    int level = 0;
    amrex::Real time = 0.0;
    amrex::Real muene = 0.0;
    amrex::Real mobility = 0.0;
    amrex::Real electron_density = 0.0;
    amrex::Real efield_mag = 0.0;
    std::array<amrex::Real, AMREX_SPACEDIM> efield{{0.0}};
    std::array<amrex::Real, AMREX_SPACEDIM> position{{0.0}};
    std::vector<amrex::Real> species;
};

MueneDumpConfig& GetMueneDumpConfig()
{
    static MueneDumpConfig cfg;
    static bool initialized = false;
    if (!initialized)
    {
        amrex::ParmParse pp("vidyut");
        pp.query("muene_dump_enable", cfg.enabled);
        pp.query("muene_dump_threshold", cfg.threshold);
        pp.query("muene_dump_max_records", cfg.max_records_per_step);
        pp.query("muene_dump_file", cfg.file);
        int append_rank = static_cast<int>(cfg.append_rank_suffix);
        if (pp.query("muene_dump_append_rank", append_rank))
        {
            cfg.append_rank_suffix = append_rank != 0;
        }
        initialized = true;
    }
    return cfg;
}

std::string BuildMueneDumpFilename(const MueneDumpConfig& cfg)
{
    if (!cfg.append_rank_suffix)
    {
        return cfg.file;
    }
    std::ostringstream os;
    os << cfg.file << ".rank" << ParallelDescriptor::MyProc();
    return os.str();
}

void WriteMueneRecords(
    const MueneDumpConfig& cfg,
    const std::vector<MueneDumpRecord>& records)
{
    if (records.empty()) return;
    std::ofstream ofs(
        BuildMueneDumpFilename(cfg), std::ios::app | std::ios::out);
    if (!ofs.good()) return;
    ofs << std::scientific << std::setprecision(10);
    for (auto const& rec : records)
    {
        ofs << "time=" << rec.time << " level=" << rec.level << " cell="
            << rec.cell << " pos=";
        ofs << "(";
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            ofs << rec.position[d];
            if (d != AMREX_SPACEDIM - 1) ofs << ",";
        }
        ofs << ")";
        ofs << " mu_e_ne=" << rec.muene << " mu=" << rec.mobility
            << " n_e=" << rec.electron_density << " |E|="
            << rec.efield_mag << " E=";
        ofs << "(";
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            ofs << rec.efield[d];
            if (d != AMREX_SPACEDIM - 1) ofs << ",";
        }
        ofs << ")";
        ofs << " species=";
        ofs << "[";
        for (std::size_t sp = 0; sp < rec.species.size(); ++sp)
        {
            ofs << rec.species[sp];
            if (sp + 1 != rec.species.size()) ofs << ",";
        }
        ofs << "]\n";
    }
}
} // namespace


// a wrapper for EstTimeStep
void Vidyut::ComputeDt(
    amrex::Real cur_time,
    amrex::Real dt_delay,
    amrex::Real dt_edrift,
    amrex::Real dt_ediff,
    amrex::Real dt_diel_relax)
{
    BL_PROFILE("vidyut::ComputeDt()");
    if (adaptive_dt && cur_time > dt_delay)
    {
        amrex::Real old_dt = dt[0];
        amrex::Real trans_min_dt = std::numeric_limits<Real>::max();
        amrex::Real adp_dt = std::numeric_limits<Real>::max();
        if (do_transport)
            trans_min_dt =
                std::min(dt_edrift * advective_cfl, dt_ediff * diffusive_cfl);
        adp_dt = std::min(trans_min_dt, dt_diel_relax * dielectric_cfl);
        if (adp_dt > dt_max) adp_dt = dt_max;
        if (adp_dt < dt_min) adp_dt = dt_min;
        dt[0] = std::min(old_dt * dt_stretch, adp_dt);
    } else
    {
        dt[0] = fixed_dt; // from input file
    }

    for (int lev = 1; lev <= finest_level; ++lev)
    {
        dt[lev] = dt[lev - 1];
    }
}

// compute dt from CFL considerations
void Vidyut::find_time_scales(
    int lev,
    amrex::Real& dt_edrift,
    amrex::Real& dt_ediff,
    amrex::Real& dt_diel_relax)
{
    BL_PROFILE("Vidyut::find_time_scales()");
    dt_edrift = std::numeric_limits<Real>::max();
    dt_diel_relax = std::numeric_limits<Real>::max();
    dt_ediff = std::numeric_limits<Real>::max();

    const auto dx = geom[lev].CellSizeArray();
    MultiFab& S_new = phi_new[lev];

    amrex::Real captured_gastemp = gas_temperature;
    amrex::Real captured_gaspres = gas_pressure;
    int eidx = E_IDX;

    MultiFab edriftvel(S_new.boxArray(), S_new.DistributionMap(), 1, 0);
    MultiFab ediff(S_new.boxArray(), S_new.DistributionMap(), 1, 0);
    MultiFab mue_ne(S_new.boxArray(), S_new.DistributionMap(), 1, 0);
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
        auto state_arrays = S_new.arrays();
        auto edriftvel_arrays = edriftvel.arrays();
        auto ediff_arrays = ediff.arrays();
        auto mue_ne_arrays = mue_ne.arrays();
        auto prob_lo = geom[lev].ProbLoArray();

        amrex::ParallelFor(
            S_new, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto state_array = state_arrays[nbx];
                auto edriftvel_array = edriftvel_arrays[nbx];
                auto ediff_array = ediff_arrays[nbx];
                auto mue_ne_array = mue_ne_arrays[nbx];

                amrex::Real etemp = state_array(i, j, k, ETEMP_ID);
                amrex::Real Esum = 0.0;
                for (int dim = 0; dim < AMREX_SPACEDIM; dim++)
                    Esum += amrex::Math::powi<2>(
                        state_array(i, j, k, EFX_ID + dim));
                amrex::Real efield_mag = std::sqrt(Esum);

                amrex::Real ndens = 0.0;
                for (int sp = 0; sp < NUM_SPECIES; sp++)
                    ndens += state_array(i, j, k, sp);

                amrex::Real dcoeff =
                    specDiff(eidx, etemp, ndens, efield_mag, captured_gastemp);

                amrex::Real mu =
                    specMob(eidx, etemp, ndens, efield_mag, captured_gastemp);

                edriftvel_array(i, j, k) = amrex::Math::abs(mu) * efield_mag;
                ediff_array(i, j, k) = dcoeff;
                mue_ne_array(i, j, k) =
                    amrex::Math::abs(mu) * state_array(i, j, k, eidx);
            });
    }

    amrex::Gpu::streamSynchronize();

    amrex::Real max_edriftvel_local = edriftvel.norm0(0, 0, true);
    amrex::Real max_ediff_local = ediff.norm0(0, 0, true);
    amrex::Real max_muene_local = mue_ne.norm0(0, 0, true);

    amrex::Real max_edriftvel = max_edriftvel_local;
    amrex::Real max_ediff = max_ediff_local;
    amrex::Real max_muene = max_muene_local;
    ParallelDescriptor::ReduceRealMax(max_edriftvel);
    ParallelDescriptor::ReduceRealMax(max_ediff);
    ParallelDescriptor::ReduceRealMax(max_muene);

    if (max_edriftvel > 0)
    {
        for (int i = 0; i < AMREX_SPACEDIM; i++)
        {
            dt_edrift = std::min(dt_edrift, dx[i] / max_edriftvel);
        }
    }
    if (max_ediff > 0)
    {
        for (int i = 0; i < AMREX_SPACEDIM; i++)
        {
            dt_ediff = std::min(
                dt_ediff, 0.5 * dx[i] * dx[i] / max_ediff / AMREX_SPACEDIM);
        }
    }
    if (max_muene > 0)
    {
        dt_diel_relax = EPS0 / ECHARGE / max_muene;
    }

    ParallelDescriptor::ReduceRealMin(dt_edrift);
    ParallelDescriptor::ReduceRealMin(dt_ediff);
    ParallelDescriptor::ReduceRealMin(dt_diel_relax);

    const auto& muene_cfg = GetMueneDumpConfig();
    if (muene_cfg.enabled && max_muene >= muene_cfg.threshold &&
        max_muene_local >= muene_cfg.threshold)
    {
        int records_left = std::max(1, muene_cfg.max_records_per_step);
        std::vector<MueneDumpRecord> local_records;
        local_records.reserve(records_left);
        const auto prob_lo = geom[lev].ProbLoArray();

        for (MFIter mfi(S_new); mfi.isValid() && records_left > 0; ++mfi)
        {
            const Box& bx = mfi.validbox();
            auto const& state = S_new.const_array(mfi);
            auto const& mue_arr = mue_ne.const_array(mfi);

            for (BoxIterator bit(bx); bit.ok() && records_left > 0; ++bit)
            {
                const IntVect& iv = bit();
                const int i = iv[0];
                const int j = (AMREX_SPACEDIM >= 2) ? iv[1] : 0;
                const int k = (AMREX_SPACEDIM == 3) ? iv[2] : 0;
                amrex::Real muene_val = mue_arr(i, j, k);
                if (muene_val < muene_cfg.threshold) continue;

                MueneDumpRecord rec;
                rec.cell = iv;
                rec.level = lev;
                rec.time = t_new[lev];
                rec.muene = muene_val;
                rec.electron_density = state(i, j, k, eidx);
                rec.species.assign(NUM_SPECIES, 0.0);
                amrex::Real ndens = 0.0;
                for (int sp = 0; sp < NUM_SPECIES; ++sp)
                {
                    amrex::Real val = state(i, j, k, sp);
                    rec.species[sp] = val;
                    ndens += val;
                }
                amrex::Real etemp = state(i, j, k, ETEMP_ID);
                amrex::Real efield_mag = 0.0;
                for (int dim = 0; dim < AMREX_SPACEDIM; ++dim)
                {
                    amrex::Real component = state(i, j, k, EFX_ID + dim);
                    rec.efield[dim] = component;
                    efield_mag += component * component;
                }
                rec.efield_mag = std::sqrt(efield_mag);
                rec.mobility = specMob(
                    eidx, etemp, ndens, rec.efield_mag, captured_gastemp);
                for (int dim = 0; dim < AMREX_SPACEDIM; ++dim)
                {
                    rec.position[dim] =
                        prob_lo[dim] + (iv[dim] + 0.5) * dx[dim];
                }

                local_records.emplace_back(std::move(rec));
                --records_left;
            }
        }

        WriteMueneRecords(muene_cfg, local_records);
    }

    // Debug: report extremal values to diagnose dt clamps (especially during POD predictions)
    amrex::Print() << "[dt-debug] max_edriftvel=" << max_edriftvel
                   << " max_muene=" << max_muene
                   << " dt_edrift=" << dt_edrift
                   << " dt_ediff=" << dt_ediff
                   << " dt_diel_relax=" << dt_diel_relax << "\n";
}
