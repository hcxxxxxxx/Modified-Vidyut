#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_VisMF.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_MLTensorOp.H>
#include <ProbParm.H>
#include <Vidyut.H>
#include <Chemistry.H>
#include <UserFunctions.H>
#include <PlasmaChem.H>
#include <HelperFuncs.H>
#include <AMReX_MLABecLaplacian.H>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <limits>
#include <vector>

// advance solution to final time
void Vidyut::Evolve()
{
    BL_PROFILE("Vidyut::Evolve()");
    Real cur_time = t_new[0];
    int last_plot_file_step = 0;
    Real plottime = 0.0;
    Real chktime = 0.0;
    int sph_id = 0;
    int max_coarsening_level = linsolve_max_coarsening_level;

    // there is a slight issue when restart file is not a multiple
    // a plot file may get the same number with an "old" file generated
    // note: if the user changes the chk_int and plot_int, they have to
    // manually set the old values for chk_int and plot_int,chk_int_old
    // and plt_int_old, in the inputs, so that the offsets are correct
    int plotfilenum =
        amrex::Math::floor(amrex::Real(istep[0]) / amrex::Real(plot_int_old));
    int chkfilenum =
        amrex::Math::floor(amrex::Real(istep[0]) / amrex::Real(chk_int_old));
    if (plot_time > 0.0)
        plotfilenum =
            amrex::Math::floor(amrex::Real(cur_time) / amrex::Real(plot_time));
    if (chk_time > 0.0)
        chkfilenum =
            amrex::Math::floor(amrex::Real(cur_time) / amrex::Real(chk_time));
    amrex::Real dt_edrift, dt_ediff, dt_diel_relax;
    amrex::Real dt_edrift_lev, dt_ediff_lev, dt_diel_relax_lev;
    amrex::Real potential_solve_time_accum = 0.0;
    long long potential_solve_call_count = 0;

    if (track_integrated_currents)
    {
        PrintToFile("integrated_currents") << "time (sec)" << "\t";
        for (int locs = 0; locs < ncurrent_locs; locs++)
        {
            PrintToFile("integrated_currents")
                << "current_surface_" << locs << current_loc_surfaces[locs]
                << "\t";
        }
        for (int locs = 0; locs < ncurrent_locs; locs++)
        {
            PrintToFile("integrated_currents")
                << "surface_area_" << locs << current_loc_surfaces[locs]
                << "\t";
        }
        PrintToFile("integrated_currents") << "\n";
    }

    int pod_prediction_counter = 0; // 记录已经执行的POD预测次数

    // --- POD采样/预测周期参数 ---
    // 支持“warmup 50个周期 -> 第51周期采样100步 -> 第52周期仅在这些步做POD”流程。
    // 当用户提供 pod_warmup_steps / pod_sampling_cycle / pod_prediction_cycle 时启用，否则回退到旧逻辑。

    // 估算单个周期的步数：优先使用电压频率，其次退化为 (sample_interval * training_steps)。
    int steps_per_period = 0;
    if (voltage_profile == 1 && voltage_freq > 0.0 && dt[0] > 0.0)
    {
        steps_per_period = static_cast<int>(
            std::llround(1.0 / (voltage_freq * dt[0])));
    }
    if (steps_per_period <= 0)
    {
        steps_per_period = pod_sample_interval * pod_training_steps;
    }
    if (steps_per_period <= 0) { steps_per_period = 1; }

    const bool cycle_schedule_requested =
        pod_enabled &&
        (pod_sampling_cycle > 0 || pod_prediction_cycle > 0 ||
         pod_warmup_steps >= steps_per_period);

    pod_prediction_steps_list.clear();
    pod_sampled_steps.clear();
    if (cycle_schedule_requested)
    {
        const int default_sampling_cycle =
            std::max(1, pod_warmup_steps / steps_per_period + 1);
        const int true_cycle_index =
            std::max(1, istep[0] / steps_per_period + 1);

        int sampling_cycle_index =
            (pod_sampling_cycle > 0) ? pod_sampling_cycle : default_sampling_cycle;
        if (pod_sampling_cycle <= 0 && istep[0] >= pod_warmup_steps &&
            true_cycle_index > sampling_cycle_index)
        {
            amrex::Print() << "[POD] Restart-aware adjustment: sampling cycle "
                           << sampling_cycle_index << " -> " << true_cycle_index
                           << " (istep=" << istep[0] << ")" << std::endl;
            sampling_cycle_index = true_cycle_index;
        }

        int prediction_cycle_index =
            (pod_prediction_cycle > 0) ? pod_prediction_cycle
                                       : (sampling_cycle_index + 1);
        if (pod_prediction_cycle <= 0)
        {
            int desired_prediction_cycle = std::max(sampling_cycle_index + 1,
                true_cycle_index + (true_cycle_index >= sampling_cycle_index ? 1 : 0));
            if (desired_prediction_cycle > prediction_cycle_index)
            {
                amrex::Print()
                    << "[POD] Restart-aware adjustment: prediction cycle "
                    << prediction_cycle_index << " -> " << desired_prediction_cycle
                    << " (istep=" << istep[0] << ")" << std::endl;
                prediction_cycle_index = desired_prediction_cycle;
            }
        }

        const int cycle_start = (sampling_cycle_index - 1) * steps_per_period;
        const int sample_target =
            std::max(1, std::min(pod_training_steps, steps_per_period));

        if (pod_sampled_steps.empty())
        {
            pod_sampled_steps.reserve(sample_target);
            for (int i = 0; i < sample_target; ++i)
            {
                const Real frac =
                    (static_cast<Real>(i) + Real(0.5)) /
                    static_cast<Real>(sample_target);
                int local_offset = static_cast<int>(std::floor(frac * steps_per_period));
                if (local_offset < 0) local_offset = 0;
                if (local_offset >= steps_per_period)
                    local_offset = steps_per_period - 1;
                pod_sampled_steps.push_back(cycle_start + local_offset);
            }

            std::sort(pod_sampled_steps.begin(), pod_sampled_steps.end());
            pod_sampled_steps.erase(
                std::unique(pod_sampled_steps.begin(), pod_sampled_steps.end()),
                pod_sampled_steps.end());

            if (!pod_sampled_steps.empty())
            {
                pod_sampled_steps.back() = cycle_start + steps_per_period - 1;
            }

            amrex::Print() << "[POD] Sampling cycle " << sampling_cycle_index
                           << " (" << steps_per_period
                           << " steps) selecting " << pod_sampled_steps.size()
                           << " snapshot steps." << std::endl;
            amrex::Print() << "[POD] Sampling steps: ";
            for (int s : pod_sampled_steps) { amrex::Print() << s << " "; }
            amrex::Print() << "\n";
        }

        const int prediction_cycle_start =
            (prediction_cycle_index - 1) * steps_per_period;
        const int prediction_cycle_end =
            prediction_cycle_start + steps_per_period;

        // Prediction scheduling modes:
        // 1) pod_predict_full_cycle = true  -> use POD on every prediction-cycle step.
        // 2) default -> map sampled steps to same-phase prediction steps.
        // If no sampled steps are available, fall back to full-cycle coverage.
        pod_prediction_steps_list.reserve(
            pod_predict_full_cycle
                ? steps_per_period
                : ((int)pod_sampled_steps.size() > 0
                       ? (int)pod_sampled_steps.size()
                       : steps_per_period));

        if (pod_predict_full_cycle)
        {
            for (int s = prediction_cycle_start; s < prediction_cycle_end; ++s)
            {
                pod_prediction_steps_list.push_back(s);
            }
        }
        else if (!pod_sampled_steps.empty())
        {
            for (int sampled_step : pod_sampled_steps)
            {
                int local_offset = sampled_step - cycle_start; // offset within sampling cycle
                if (local_offset < 0) local_offset = 0;
                if (local_offset >= steps_per_period) local_offset = steps_per_period - 1;
                int pred_step = prediction_cycle_start + local_offset;
                // clamp to prediction cycle bounds just in case
                if (pred_step < prediction_cycle_start) pred_step = prediction_cycle_start;
                if (pred_step >= prediction_cycle_end) pred_step = prediction_cycle_end - 1;
                pod_prediction_steps_list.push_back(pred_step);
            }
            // ensure uniqueness and ordering in case of duplicates
            std::sort(pod_prediction_steps_list.begin(), pod_prediction_steps_list.end());
            pod_prediction_steps_list.erase(
                std::unique(pod_prediction_steps_list.begin(), pod_prediction_steps_list.end()),
                pod_prediction_steps_list.end());
        }
        else
        {
            // fallback: full-cycle coverage (legacy behavior)
            for (int s = prediction_cycle_start; s < prediction_cycle_end; ++s)
            {
                pod_prediction_steps_list.push_back(s);
            }
        }

        if (!pod_prediction_steps_list.empty())
        {
            if (pod_predict_full_cycle)
            {
                amrex::Print() << "[POD] Prediction cycle " << prediction_cycle_index
                               << " will use POD on ALL "
                               << pod_prediction_steps_list.size()
                               << " steps (forced full-cycle mode)." << std::endl;
            }
            else if (!pod_sampled_steps.empty())
            {
                amrex::Print() << "[POD] Prediction cycle " << prediction_cycle_index
                               << " will use POD on "
                               << pod_prediction_steps_list.size()
                               << " phase-matched sampled steps." << std::endl;
            }
            else
            {
                amrex::Print() << "[POD] Prediction cycle " << prediction_cycle_index
                               << " will use POD on ALL "
                               << pod_prediction_steps_list.size()
                               << " steps (full-cycle fallback)." << std::endl;
            }
            amrex::Print() << "[POD] Prediction range: step "
                           << pod_prediction_steps_list.front()
                           << " -> " << pod_prediction_steps_list.back()
                           << "\n";
        }
    }

    const bool selective_pod_schedule =
        cycle_schedule_requested && !pod_prediction_steps_list.empty();
    const bool selective_sampling_schedule =
        cycle_schedule_requested && !pod_sampled_steps.empty();
    if (cycle_schedule_requested)
    {
        pod_schedule_ready = selective_pod_schedule;
        pod_steps_per_period = steps_per_period;
    } else
    {
        pod_schedule_ready = false;
        pod_steps_per_period = steps_per_period;
    }
    const int planned_pod_predictions = selective_pod_schedule
                              ? static_cast<int>(
                                  pod_prediction_steps_list.size())
                              : pod_prediction_steps;

    const int phase_replace_target_cycle_end_eff =
        (phase_replace_target_cycle_end > 0)
            ? phase_replace_target_cycle_end
            : phase_replace_target_cycle;

    const bool phase_replace_enabled =
        (phase_replace_potential_enable != 0) &&
        (phase_replace_source_cycle > 0) &&
        (phase_replace_target_cycle > 0) &&
        (phase_replace_source_cycle < phase_replace_target_cycle) &&
        (phase_replace_target_cycle_end_eff >= phase_replace_target_cycle);

    std::vector<Vector<Real>> phase_source_potential;
    std::vector<char> phase_source_available;
    int phase_store_count = 0;
    int phase_replace_count = 0;
    int phase_replace_missing_count = 0;

    if (phase_replace_enabled)
    {
        phase_source_potential.resize(steps_per_period);
        phase_source_available.assign(steps_per_period, 0);
        amrex::Print() << "[PHASE-REPLACE] enabled with cycle length="
                       << steps_per_period
                       << " source_cycle=" << phase_replace_source_cycle
                       << " target_cycle_range=[" << phase_replace_target_cycle
                       << "," << phase_replace_target_cycle_end_eff << "]"
                       << "\n";
    } else if (phase_replace_potential_enable)
    {
        amrex::Print() << "[PHASE-REPLACE] requested but invalid config. "
                       << "Need source_cycle>0, target_cycle>0, source<target and target_end>=target_start.\n";
    }

    std::vector<int> compare_output_components;
    if (compare_output_enable)
    {
        std::set<int> comp_set;
        if (compare_output_all_species)
        {
            for (int sp = 0; sp < NUM_SPECIES; ++sp)
            {
                comp_set.insert(sp);
            }
        }
        for (int spid : compare_species_ids)
        {
            if (spid >= 0 && spid < NUM_SPECIES)
            {
                comp_set.insert(spid);
            }
        }
        if (compare_output_include_potential)
        {
            comp_set.insert(POT_ID);
        }

        compare_output_components.assign(comp_set.begin(), comp_set.end());

        if (compare_output_components.empty())
        {
            amrex::Print()
                << "[COMPARE] compare_output_enable=1 but no valid components selected; "
                << "no extra profile files will be written."
                << std::endl;
        } else
        {
            amrex::Print() << "[COMPARE] Selected components for profile dump: ";
            for (int comp : compare_output_components)
            {
                if (comp >= 0 && comp < static_cast<int>(allvarnames.size()))
                {
                    amrex::Print() << comp << "(" << allvarnames[comp] << ") ";
                } else
                {
                    amrex::Print() << comp << "(unknown) ";
                }
            }
            amrex::Print() << std::endl;
        }
    }

    for (int step = istep[0]; step < max_step && cur_time < stop_time; ++step)
    {
        amrex::Real strt_time = amrex::second();
        amrex::Print() << "\nCoarse STEP " << step + 1 << " starts ..."
                       << std::endl;

        dt_edrift = std::numeric_limits<Real>::max();
        dt_diel_relax = std::numeric_limits<Real>::max();
        dt_ediff = std::numeric_limits<Real>::max();

        for (int lev = 0; lev <= finest_level; lev++)
        {
            find_time_scales(
                lev, dt_edrift_lev, dt_ediff_lev, dt_diel_relax_lev);
            if (evolve_verbose)
            {
                amrex::Print()
                    << "electron drift, diffusion and dielectric relaxation "
                       "time scales at level (sec):"
                    << lev << "\t" << dt_edrift_lev << "\t" << dt_ediff_lev
                    << "\t" << dt_diel_relax_lev << "\n";
            }

            if (dt_edrift_lev < dt_edrift)
            {
                dt_edrift = dt_edrift_lev;
            }
            if (dt_ediff_lev < dt_ediff)
            {
                dt_ediff = dt_ediff_lev;
            }
            if (dt_diel_relax_lev < dt_diel_relax)
            {
                dt_diel_relax = dt_diel_relax_lev;
            }
        }

        amrex::Print() << "global minimum electron drift, diffusion and "
                          "dielectric relaxation time scales (sec):"
                       << dt_edrift << "\t" << dt_ediff << "\t" << dt_diel_relax
                       << "\n";

        ComputeDt(
            cur_time, adaptive_dt_delay, dt_edrift, dt_ediff, dt_diel_relax);

        if (max_level > 0 && regrid_int > 0) // We may need to regrid
        {
            if (istep[0] % regrid_int == 0)
            {
                if (evolve_verbose)
                {
                    amrex::Print() << "regridding\n";
                }
                regrid(0, cur_time);
            }
        }

        if (evolve_verbose)
        {
            for (int lev = 0; lev <= finest_level; lev++)
            {
                amrex::Print()
                    << "[Level " << lev << " step " << istep[lev] + 1 << "] ";
                amrex::Print() << "ADVANCE with time = " << t_new[lev]
                               << " dt = " << dt[0] << std::endl;
            }
        }
        amrex::Real dt_common = dt[0]; // no subcycling

        // ngrow fillpatch set in Vidyut.cpp
        // depending on hyperbolic order
        int num_grow = ngrow_for_fillpatch;

        bool use_pod_this_step = false;
        int pod_schedule_slot = -1;
        if (pod_active)
        {
            if (selective_pod_schedule)
            {
                auto it = std::lower_bound(
                    pod_prediction_steps_list.begin(),
                    pod_prediction_steps_list.end(), step);
                if (it != pod_prediction_steps_list.end() && *it == step)
                {
                    use_pod_this_step = true;
                    pod_schedule_slot = static_cast<int>(
                        it - pod_prediction_steps_list.begin());
                }
            } else if (pod_prediction_counter < pod_prediction_steps)
            {
                use_pod_this_step = true;
            }
        }
        bool used_pod_this_step = false;

        // face centered solution gradients
        Vector<Array<MultiFab, AMREX_SPACEDIM>> gradne_fc(finest_level + 1);
        Vector<Array<MultiFab, AMREX_SPACEDIM>> grad_fc(finest_level + 1);

        // Solution and sources MFs
        Vector<MultiFab> expl_src(finest_level + 1);
        Vector<MultiFab> rxn_src(finest_level + 1);
        Vector<MultiFab> Sborder(finest_level + 1);
        Vector<MultiFab> Sborder_old(finest_level + 1);
        Vector<MultiFab> phi_tmp(finest_level + 1);
        Vector<MultiFab> photoion_src(finest_level + 1);
        // this is declared only to copy to phi, so that it can be used to
        // post-process as a variable
        Vector<MultiFab> photoion_src_total(finest_level + 1);

        // face centered efield
        Vector<Array<MultiFab, AMREX_SPACEDIM>> efield_fc(finest_level + 1);

        // copy new to old and update time
        for (int lev = 0; lev <= finest_level; lev++)
        {
            phi_tmp[lev].define(
                grids[lev], dmap[lev], phi_new[lev].nComp(),
                phi_new[lev].nGrow());
            phi_tmp[lev].setVal(0.0);
            amrex::MultiFab::Copy(
                phi_old[lev], phi_new[lev], 0, 0, phi_new[lev].nComp(), 0);
            amrex::MultiFab::Copy(
                phi_tmp[lev], phi_new[lev], 0, 0, phi_new[lev].nComp(), 0);
            t_old[lev] = t_new[lev];
            t_new[lev] += dt_common;
        }

        // allocate flux, expl_src, Sborder
        for (int lev = 0; lev <= finest_level; lev++)
        {
            Sborder[lev].define(
                grids[lev], dmap[lev], phi_new[lev].nComp(), num_grow);
            Sborder[lev].setVal(0.0);

            Sborder_old[lev].define(
                grids[lev], dmap[lev], phi_new[lev].nComp(), num_grow);
            Sborder_old[lev].setVal(0.0);

            FillPatch(
                lev, cur_time, Sborder_old[lev], 0, Sborder_old[lev].nComp());

            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
            {
                BoxArray ba = grids[lev];
                ba.surroundingNodes(idim);

                efield_fc[lev][idim].define(ba, dmap[lev], 1, 0);
                efield_fc[lev][idim].setVal(0.0);

                gradne_fc[lev][idim].define(ba, dmap[lev], 1, 0);
                gradne_fc[lev][idim].setVal(0.0);

                grad_fc[lev][idim].define(ba, dmap[lev], 1, 0);
                grad_fc[lev][idim].setVal(0.0);
            }

            expl_src[lev].define(grids[lev], dmap[lev], NUM_SPECIES + 1, 0);
            expl_src[lev].setVal(0.0);

            rxn_src[lev].define(grids[lev], dmap[lev], NUM_SPECIES + 1, 0);
            rxn_src[lev].setVal(0.0);

            photoion_src[lev].define(grids[lev], dmap[lev], 1, num_grow);
            photoion_src[lev].setVal(0.0);

            photoion_src_total[lev].define(grids[lev], dmap[lev], 1, num_grow);
            photoion_src_total[lev].setVal(0.0);
        }

        for (int niter = 0; niter < num_timestep_correctors; niter++)
        {
            // for second order accuracy in mid-point method
            amrex::Real time_offset = (niter > 0) ? 0.5 * dt_common : 0.0;

            const int current_cycle = phase_replace_enabled
                                          ? (step / steps_per_period + 1)
                                          : -1;
            const int phase_idx = phase_replace_enabled
                                      ? (step % steps_per_period)
                                      : -1;
            const bool phase_replace_source_step =
                phase_replace_enabled &&
                (current_cycle == phase_replace_source_cycle);
            const bool phase_replace_target_step =
                phase_replace_enabled &&
                (current_cycle >= phase_replace_target_cycle) &&
                (current_cycle <= phase_replace_target_cycle_end_eff);
            const bool phase_source_ready =
                phase_replace_enabled && phase_idx >= 0 &&
                phase_idx < static_cast<int>(phase_source_available.size()) &&
                phase_source_available[phase_idx];
            const bool skip_potential_solve_this_step =
                (phase_replace_skip_potential_solve != 0) &&
                phase_replace_target_step && phase_source_ready &&
                !(use_pod_this_step && pod_active);

            // reset all
            for (int lev = 0; lev <= finest_level; lev++)
            {
                Sborder[lev].setVal(0.0);

                // grab phi_new all the time
                // at first iter phi new and old are same
                FillPatch(
                    lev, cur_time + dt_common, Sborder[lev], 0,
                    Sborder[lev].nComp());

                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
                {
                    gradne_fc[lev][idim].setVal(0.0);
                    grad_fc[lev][idim].setVal(0.0);
                    efield_fc[lev][idim].setVal(0.0);
                }
                expl_src[lev].setVal(0.0);
                rxn_src[lev].setVal(0.0);
                photoion_src[lev].setVal(0.0);
                photoion_src_total[lev].setVal(0.0);
            }

            // add dt/2 after niter=0
            // --- 新POD/MLMG分支 ---
            if (use_pod_this_step && pod_active) {
                if (niter == 0)
                {
                    amrex::Print() << "[POD] Predicting global step "
                                   << step + 1;
                    if (pod_schedule_slot >= 0)
                    {
                        int slot_total = std::max(1, planned_pod_predictions);
                        amrex::Print()
                            << " (slot " << pod_schedule_slot + 1 << "/"
                            << slot_total << ")";
                    }
                    amrex::Print() << "\n";
                }
                pod_prediction_global_step = step + 1;
                pod_predict_potential_and_efield(
                    cur_time + time_offset, Sborder, pot_bc_lo, pot_bc_hi,
                    efield_fc);
                used_pod_this_step = true;
            } else if (skip_potential_solve_this_step) {
                if (niter == 0 &&
                    ((phase_replace_count < 5) || ((step + 1) % 500 == 0)))
                {
                    amrex::Print()
                        << "[PHASE-REPLACE] step " << step + 1
                        << " cycle=" << current_cycle
                        << " phase_idx=" << phase_idx
                        << " skip solve_potential and use stored source profile\n";
                }
            } else {
                amrex::Real potential_solve_t0 = amrex::second();
                solve_potential(
                    cur_time + time_offset, Sborder, pot_bc_lo, pot_bc_hi,
                    efield_fc);
                potential_solve_time_accum += (amrex::second() - potential_solve_t0);
                ++potential_solve_call_count;
            }

            if (phase_replace_enabled)
            {
                if (phase_replace_source_step)
                {
                    phase_source_potential[phase_idx] =
                        extract_solution_profile(phi_new[0], 0, POT_ID);
                    if (!phase_source_available[phase_idx])
                    {
                        phase_source_available[phase_idx] = 1;
                        ++phase_store_count;
                    }
                }
                else if (phase_replace_target_step)
                {
                    if (phase_source_ready)
                    {
                        const Vector<Real>& repl_profile =
                            phase_source_potential[phase_idx];
                        const Box& domain = geom[0].Domain();
                        const int ilo = domain.smallEnd(0);
                        const int nx = static_cast<int>(repl_profile.size());
                        auto phi_arrays = phi_new[0].arrays();
                        const Real* prof_ptr = repl_profile.data();

                        amrex::ParallelFor(
                            phi_new[0],
                            [=] AMREX_GPU_DEVICE(
                                int nbx, int i, int j, int k) noexcept {
                                auto phi_arr = phi_arrays[nbx];
                                const int idx = i - ilo;
                                if (idx >= 0 && idx < nx)
                                {
                                    phi_arr(i, j, k, POT_ID) = prof_ptr[idx];
                                }
                            });

                        amrex::MultiFab::Copy(
                            Sborder[0], phi_new[0], POT_ID, POT_ID, 1, 0);

                        update_cc_efields(Sborder);

                        for (int ilev = 0; ilev <= finest_level; ilev++)
                        {
                            MultiFab phi_tmp(
                                phi_new[ilev].boxArray(),
                                phi_new[ilev].DistributionMap(), 1, 1);
                            phi_tmp.setVal(0.0);
                            MultiFab::Copy(phi_tmp, phi_new[ilev], POT_ID, 0, 1, 0);
                            phi_tmp.FillBoundary(0, 1, geom[ilev].periodicity());

                            const auto dom = geom[ilev].Domain();
                            const int dom_ilo = dom.smallEnd(0);
                            const int dom_ihi = dom.bigEnd(0);

                            const int vprof_l = voltage_profile;
                            const Real vfreq_l = voltage_freq;
                            const Real vdur_l = voltage_dur;
                            const Real vcen_l = voltage_center;
                            const Real v_lo = get_applied_potential(
                                cur_time + time_offset, -1, vprof_l,
                                voltage_amp_lo[0], voltage_amp_hi[0],
                                vfreq_l, vdur_l, vcen_l);
                            const Real v_hi = get_applied_potential(
                                cur_time + time_offset, +1, vprof_l,
                                voltage_amp_lo[0], voltage_amp_hi[0],
                                vfreq_l, vdur_l, vcen_l);

                            for (MFIter mfi(phi_tmp); mfi.isValid(); ++mfi)
                            {
                                const Box& vbox = mfi.validbox();
                                Array4<Real> phi_arr = phi_tmp.array(mfi);

                                if (vbox.smallEnd(0) == dom_ilo)
                                {
                                    Box glo = amrex::adjCellLo(vbox, 0, 1);
                                    amrex::ParallelFor(
                                        glo,
                                        [=] AMREX_GPU_DEVICE(
                                            int i, int j, int k) noexcept {
                                            phi_arr(i, j, k) = v_lo;
                                        });
                                }
                                if (vbox.bigEnd(0) == dom_ihi)
                                {
                                    Box ghi = amrex::adjCellHi(vbox, 0, 1);
                                    amrex::ParallelFor(
                                        ghi,
                                        [=] AMREX_GPU_DEVICE(
                                            int i, int j, int k) noexcept {
                                            phi_arr(i, j, k) = v_hi;
                                        });
                                }
                            }

                            compute_efield_from_potential_gradient(
                                phi_tmp, efield_fc[ilev]);
                        }

                        ++phase_replace_count;
                        if (phase_replace_count <= 5 ||
                            (phase_replace_count % 500) == 0)
                        {
                            amrex::Print() << "[PHASE-REPLACE] step " << step + 1
                                           << " cycle=" << current_cycle
                                           << " phase_idx=" << phase_idx
                                           << " replaced with source cycle "
                                           << phase_replace_source_cycle << "\n";
                        }
                    }
                    else
                    {
                        ++phase_replace_missing_count;
                        if (phase_replace_missing_count <= 10)
                        {
                            amrex::Print() << "[PHASE-REPLACE] WARNING step "
                                           << step + 1
                                           << " missing source profile for phase_idx="
                                           << phase_idx << "\n";
                        }
                    }
                }
            }

            // fillpatching here to get the latest potentials in
            // sborder so that it can be used in efield calc
            for (int lev = 0; lev <= finest_level; lev++)
            {
                Sborder[lev].setVal(0.0);
                FillPatch(
                    lev, cur_time + dt_common, Sborder[lev], 0,
                    Sborder[lev].nComp());
            }

            if (using_ib)
            {
                correct_efields_ib(Sborder, efield_fc, cur_time);
                // fillpatching here to get the latest efields
                // in sborder so that it can be used in drift vel calcs
                // may be there is a clever way to improve performance
                for (int lev = 0; lev <= finest_level; lev++)
                {
                    Sborder[lev].setVal(0.0);
                    FillPatch(
                        lev, cur_time + dt_common, Sborder[lev], 0,
                        Sborder[lev].nComp());
                }
            }

            // Calculate the reactive source terms for all species/levels
            if (do_reactions)
            {
                update_rxnsrc_at_all_levels(
                    Sborder, rxn_src, cur_time + time_offset);
            }

            if (do_photoionization)
            {
                // First add the photoionization source jth component to the
                // total photoionization source multifab In the same loop over
                // levels, add the inidividual components to rxn_src
                for (int pterm = 0; pterm < 3; pterm++)
                {
                    solve_photoionization(
                        cur_time + time_offset, Sborder, photoion_bc_lo,
                        photoion_bc_hi, photoion_src, pterm);
                    for (int ilev = 0; ilev <= finest_level; ilev++)
                    {
                        amrex::MultiFab::Saxpy(
                            photoion_src_total[ilev], 1.0, photoion_src[ilev],
                            0, 0, 1, 0);
                        amrex::MultiFab::Saxpy(
                            rxn_src[ilev], 1.0, photoion_src[ilev], 0, E_ID, 1,
                            0);
                        amrex::MultiFab::Saxpy(
                            rxn_src[ilev], 1.0, photoion_src[ilev], 0,
                            photoion_ID, 1, 0);
                    }
                }
                for (int ilev = 0; ilev <= finest_level; ilev++)
                {
                    // Copy the photion_src_total multifab to the state vector
                    amrex::Copy(
                        Sborder[ilev], photoion_src_total[ilev], 0,
                        PHOTO_ION_SRC_ID, 1, 0);
                }
            }

            // electron density solve
            update_explsrc_at_all_levels(
                E_IDX, 1, Sborder, rxn_src, expl_src, eden_bc_lo, eden_bc_hi,
                cur_time + time_offset);

            implicit_solve_scalar(
                cur_time + time_offset, dt_common, E_IDX, 1, Sborder,
                Sborder_old, expl_src, eden_bc_lo, eden_bc_hi, gradne_fc);

            // electron energy solve
            if (elecenergy_solve)
            {
                update_explsrc_at_all_levels(
                    EEN_ID, 1, Sborder, rxn_src, expl_src, eenrg_bc_lo,
                    eenrg_bc_hi, cur_time + time_offset);

                for (int lev = 0; lev <= finest_level; lev++)
                {
                    amrex::Print() << "[EEN-DEBUG lev=" << lev << "] BEFORE compute_elecenergy_source:"
                        << " efield_fc[0] min=" << efield_fc[lev][0].min(0)
                        << " max=" << efield_fc[lev][0].max(0)
                        << " expl_src[EEN_ID] min=" << expl_src[lev].min(EEN_ID)
                        << " max=" << expl_src[lev].max(EEN_ID)
                        << " Sborder_old[EEN_ID] min=" << Sborder_old[lev].min(EEN_ID)
                        << " max=" << Sborder_old[lev].max(EEN_ID) << "\n";
                    compute_elecenergy_source(
                        lev, Sborder[lev], rxn_src[lev], efield_fc[lev],
                        gradne_fc[lev], expl_src[lev], cur_time + time_offset,
                        dt_common, floor_jh);
                    amrex::Print() << "[EEN-DEBUG lev=" << lev << "] AFTER compute_elecenergy_source:"
                        << " expl_src[EEN_ID] min=" << expl_src[lev].min(EEN_ID)
                        << " max=" << expl_src[lev].max(EEN_ID) << "\n";
                }

                implicit_solve_scalar(
                    cur_time + time_offset, dt_common, EEN_ID, 1, Sborder,
                    Sborder_old, expl_src, eenrg_bc_lo, eenrg_bc_hi, grad_fc);
            }

            if (using_LFA)
            {
                for (int lev = 0; lev <= finest_level; lev++)
                {
                    compute_electemp_lfa(
                        lev, Sborder[lev], cur_time + time_offset);
                }
            }

            if (!multicompsolves)
            {
                // all species except electrons solve
                // Note that this can be done with chunk size=1, but cannot
                // avoid this if loop because some chemistry files may not
                // order ions/neutrals as contiguous species
                for (unsigned int ind = 0; ind < NUM_SPECIES; ind++)
                {
                    bool solveflag = true;
                    auto it = std::find(
                        bg_specid_list.begin(), bg_specid_list.end(), ind);
                    if (it != bg_specid_list.end())
                    {
                        solveflag = false;
                    }
                    if (ind == E_IDX)
                    {
                        solveflag = false;
                    }

                    if (solveflag)
                    {
                        // ions
                        if (plasmachem::get_charge(ind) != 0)
                        {
                            update_explsrc_at_all_levels(
                                ind, 1, Sborder, rxn_src, expl_src, ion_bc_lo,
                                ion_bc_hi, cur_time + time_offset);

                            implicit_solve_scalar(
                                cur_time + time_offset, dt_common, ind, 1,
                                Sborder, Sborder_old, expl_src, ion_bc_lo,
                                ion_bc_hi, grad_fc);
                        }
                        // neutrals
                        else
                        {
                            update_explsrc_at_all_levels(
                                ind, 1, Sborder, rxn_src, expl_src,
                                neutral_bc_lo, neutral_bc_hi,
                                cur_time + time_offset);

                            implicit_solve_scalar(
                                cur_time + time_offset, dt_common, ind, 1,
                                Sborder, Sborder_old, expl_src, neutral_bc_lo,
                                neutral_bc_hi, grad_fc);
                        }
                    }
                    if (do_bg_reactions)
                    {
                        for (int ilev = 0; ilev <= finest_level; ilev++)
                        {
                            amrex::Real minspecden = min_species_density;
                            int boundspecden = bound_specden;
                            auto phi_arrays = phi_new[ilev].arrays();
                            auto rxn_arrays = rxn_src[ilev].arrays();
                            amrex::ParallelFor(
                                phi_new[ilev],
                                [=] AMREX_GPU_DEVICE(
                                    int nbx, int i, int j, int k) noexcept {
                                    auto phi_arr = phi_arrays[nbx];
                                    auto rxn_arr = rxn_arrays[nbx];
                                    phi_arr(i, j, k, ind) +=
                                        rxn_arr(i, j, k, ind) * dt_common;
                                    if (phi_arr(i, j, k, ind) < minspecden &&
                                        boundspecden)
                                    {
                                        phi_arr(i, j, k, ind) = minspecden;
                                    }
                                });
                        }
                    }
                }
            } else
            {
                if (NUM_IONS > 0)
                {
                    int comp = FIRST_ION;
                    for (comp = FIRST_ION;
                         comp <= (FIRST_ION + NUM_IONS - comp_ion_chunks);
                         comp += comp_ion_chunks)
                    {
                        update_explsrc_at_all_levels(
                            comp, comp_ion_chunks, Sborder, rxn_src, expl_src,
                            ion_bc_lo, ion_bc_hi, cur_time + time_offset);

                        implicit_solve_scalar(
                            cur_time + time_offset, dt_common, comp,
                            comp_ion_chunks, Sborder, Sborder_old, expl_src,
                            ion_bc_lo, ion_bc_hi, grad_fc);
                    }
                    if (comp != (FIRST_ION + NUM_IONS))
                    {
                        if (evolve_verbose)
                        {
                            amrex::Print() << "in slack part for ions\n";
                        }
                        // remaining slack
                        update_explsrc_at_all_levels(
                            comp, FIRST_ION + NUM_IONS - comp, Sborder, rxn_src,
                            expl_src, ion_bc_lo, ion_bc_hi,
                            cur_time + time_offset);

                        implicit_solve_scalar(
                            cur_time + time_offset, dt_common, comp,
                            FIRST_ION + NUM_IONS - comp, Sborder, Sborder_old,
                            expl_src, ion_bc_lo, ion_bc_hi, grad_fc);
                    }
                }
                if (NUM_NEUTRALS > 0)
                {
                    int comp = FIRST_NEUTRAL;
                    for (comp = FIRST_NEUTRAL;
                         comp <=
                         (FIRST_NEUTRAL + NUM_NEUTRALS - comp_neutral_chunks);
                         comp += comp_neutral_chunks)
                    {
                        update_explsrc_at_all_levels(
                            comp, comp_neutral_chunks, Sborder, rxn_src,
                            expl_src, neutral_bc_lo, neutral_bc_hi,
                            cur_time + time_offset);

                        implicit_solve_scalar(
                            cur_time + time_offset, dt_common, comp,
                            comp_neutral_chunks, Sborder, Sborder_old, expl_src,
                            neutral_bc_lo, neutral_bc_hi, grad_fc);
                    }
                    if (comp != (FIRST_NEUTRAL + NUM_NEUTRALS))
                    {
                        // remaining slack
                        if (evolve_verbose)
                        {
                            amrex::Print() << "in slack part for neutrals\n";
                        }
                        update_explsrc_at_all_levels(
                            comp, FIRST_NEUTRAL + NUM_NEUTRALS - comp, Sborder,
                            rxn_src, expl_src, neutral_bc_lo, neutral_bc_hi,
                            cur_time + time_offset);

                        implicit_solve_scalar(
                            cur_time + time_offset, dt_common, comp,
                            FIRST_NEUTRAL + NUM_NEUTRALS - comp, Sborder,
                            Sborder_old, expl_src, neutral_bc_lo, neutral_bc_hi,
                            grad_fc);
                    }

                    for (unsigned int bgind = 0; bgind < bg_specid_list.size();
                         bgind++)
                    {
                        int ind = bg_specid_list[bgind];
                        // reset phi_new
                        for (int lev = 0; lev <= finest_level; lev++)
                        {
                            amrex::MultiFab::Copy(
                                phi_new[lev], phi_old[lev], ind, ind, 1, 0);
                        }
                        if (do_bg_reactions)
                        {
                            for (int ilev = 0; ilev <= finest_level; ilev++)
                            {
                                amrex::Real minspecden = min_species_density;
                                int boundspecden = bound_specden;
                                auto phi_arrays = phi_new[ilev].arrays();
                                auto rxn_arrays = rxn_src[ilev].arrays();
                                amrex::ParallelFor(
                                    phi_new[ilev],
                                    [=] AMREX_GPU_DEVICE(
                                        int nbx, int i, int j, int k) noexcept {
                                        auto phi_arr = phi_arrays[nbx];
                                        auto rxn_arr = rxn_arrays[nbx];
                                        phi_arr(i, j, k, ind) +=
                                            rxn_arr(i, j, k, ind) * dt_common;
                                        if (phi_arr(i, j, k, ind) <
                                                minspecden &&
                                            boundspecden)
                                        {
                                            phi_arr(i, j, k, ind) = minspecden;
                                        }
                                    });
                            }
                        }
                    }
                }
            }

            if (track_surf_charge)
            {
                // getting the latest species data
                for (int lev = 0; lev <= finest_level; lev++)
                {
                    Sborder[lev].setVal(0.0);
                    FillPatch(
                        lev, cur_time + dt_common, Sborder[lev], 0,
                        Sborder[lev].nComp());
                }
                update_surf_charge(Sborder, cur_time + time_offset, dt_common);
            }

            if (track_current_den)
            {
                // getting the latest species data
                for (int lev = 0; lev <= finest_level; lev++)
                {
                    Sborder[lev].setVal(0.0);
                    FillPatch(
                        lev, cur_time + dt_common, Sborder[lev], 0,
                        Sborder[lev].nComp());
                }
                compute_current_den(Sborder);

                if (track_integrated_currents)
                {
                    compute_integrated_currents();
                }
            }

            if (niter < num_timestep_correctors - 1)
            {
                // copy new to old and update time
                for (int lev = 0; lev <= finest_level; lev++)
                {
                    if (evolve_verbose)
                    {
                        amrex::Print()
                            << "averaging state at iter:" << niter << "\n";
                    }

                    MultiFab::LinComb(
                        phi_tmp[lev], 0.5, phi_old[lev], 0, 0.5, phi_new[lev],
                        0, 0, phi_new[lev].nComp(), 0);

                    amrex::MultiFab::Copy(
                        phi_new[lev], phi_tmp[lev], 0, 0, phi_new[lev].nComp(),
                        0);
                }
            }
            amrex::Print() << "\n================== Finished timestep iter:"
                           << niter + 1 << " ================\n";
        }

        if (used_pod_this_step)
        {
            pod_prediction_counter++;
            int planned_total = std::max(1, planned_pod_predictions);
            amrex::Print() << "[POD] Completed prediction "
                           << pod_prediction_counter << " / "
                           << planned_total
                           << "  [cycle-52 total steps=" << pod_steps_per_period
                           << ", coverage=" << std::fixed << std::setprecision(2)
                           << (100.0 * pod_prediction_counter / std::max(1, pod_steps_per_period))
                           << "%]"
                           << " (global step " << step + 1
                           << ")" << std::endl;
        }

        AverageDown();

        for (int lev = 0; lev <= finest_level; lev++) ++istep[lev];

        if (evolve_verbose)
        {
            for (int lev = 0; lev <= finest_level; lev++)
            {
                amrex::Print()
                    << "[Level " << lev << " step " << istep[lev] << "] ";
                amrex::Print()
                    << "Advanced " << CountCells(lev) << " cells" << std::endl;
            }
        }

        cur_time += dt_common;
        plottime += dt_common;
        chktime += dt_common;
        Real run_time = amrex::second() - strt_time;

        amrex::Print() << "Coarse STEP " << step + 1 << " ends."
                       << " TIME = " << cur_time << " DT = " << dt_common
                       << std::endl;
        amrex::Print() << "Time step wall clock time:" << run_time << "\n";
        
        // ── POD: collect solution snapshot and feed into incremental SVD ─────
        // Guard: keep collecting until we have pod_training_steps valid snapshots.
        // Use collected_pod_solutions.size() as the counter so skipped steps
        // (e.g. step 1 where φ=0) do not reduce the final snapshot count.
        bool should_collect_snapshot = false;
        if (pod_enabled && !pod_active &&
            static_cast<int>(collected_pod_solutions.size()) < pod_training_steps)
        {
            if (selective_sampling_schedule)
            {
                should_collect_snapshot = std::binary_search(
                    pod_sampled_steps.begin(), pod_sampled_steps.end(), step);
            } else if (step >= pod_warmup_steps)
            {
                const int sample_interval = std::max(1, pod_sample_interval);
                should_collect_snapshot =
                    ((step - pod_warmup_steps) % sample_interval) == 0;
            }
        }

        if (should_collect_snapshot)
        {
            // Only collect when φ is non-zero (skip the very first step where φ=0).
            const Real phi_L2_check = phi_new[0].norm2(POT_ID);
            Real phi_min = phi_new[0].min(POT_ID);
            Real phi_max = phi_new[0].max(POT_ID);
            amrex::Print() << "  [POD DEBUG] step=" << (step + 1)
                           << " phi_L2_check=" << std::scientific
                           << phi_L2_check << " min=" << phi_min
                           << " max=" << phi_max << std::endl;
            if (phi_L2_check == 0.0)
            {
                amrex::Print() << "  [POD] step " << (step + 1)
                               << "  skipping: φ=0 (Poisson not yet solved)\n";
            } else
            {
                if (pod_last_rhs.ok())
                {
                    Vector<Real> sol_snap =
                        extract_solution_profile(phi_new[0], 0, POT_ID);
                    Vector<Real> rhs_snap =
                        extract_solution_profile(pod_last_rhs, 0, 0);
                    const int sample_step_id = step + 1;

                    Real rhs_min = pod_last_rhs.min(0);
                    Real rhs_max = pod_last_rhs.max(0);
                    Real rhs_L2 = pod_last_rhs.norm2(0);
                    amrex::Print() << "  [RHS] min=" << rhs_min
                                   << "  max=" << rhs_max
                                   << "  L2=" << rhs_L2 << std::endl;

                    // Strict one-to-one pairing: push (sol, rhs) together for the same step.
                    collected_pod_solutions.push_back(std::move(sol_snap));
                    collected_pod_rhs.push_back(std::move(rhs_snap));
                    collected_pod_solution_steps.push_back(sample_step_id);
                    collected_pod_rhs_steps.push_back(sample_step_id);
                } else
                {
                    amrex::Print() << "  [RHS] WARNING: pod_last_rhs not available at step "
                                   << (step + 1)
                                   << ", skipping paired POD sample to avoid sol/rhs mismatch\n";
                }

                amrex::Print() << "  [POD] step " << (step + 1)
                               << "  snapshots: sol="
                               << collected_pod_solutions.size()
                               << "  rhs=" << collected_pod_rhs.size()
                               << "\n";
            }
        }

        // Trigger finalization exactly when pod_training_steps valid snapshots are collected
        if ((int)collected_pod_solutions.size() == pod_training_steps
            && (int)collected_pod_rhs.size() == pod_training_steps
            && U_pod.empty()  /* only once */) {
            amrex::Print() << "\n=== POD snapshot collection complete ("
                           << pod_training_steps << " snapshots) ===\n";
            amrex::Print() << "  Solution snapshots : " << collected_pod_solutions.size() << "\n";
            amrex::Print() << "  RHS snapshots      : " << collected_pod_rhs.size() << "\n";

            const int n_sol_steps = static_cast<int>(collected_pod_solution_steps.size());
            const int n_rhs_steps = static_cast<int>(collected_pod_rhs_steps.size());
            amrex::Print() << "  Solution step IDs  : " << n_sol_steps << "\n";
            amrex::Print() << "  RHS step IDs       : " << n_rhs_steps << "\n";

            if (n_sol_steps != n_rhs_steps ||
                n_sol_steps != static_cast<int>(collected_pod_solutions.size()) ||
                n_rhs_steps != static_cast<int>(collected_pod_rhs.size())) {
                amrex::Print() << "  [POD-PAIR] WARNING: snapshot count/step-id count mismatch"
                               << " sol=" << collected_pod_solutions.size()
                               << " rhs=" << collected_pod_rhs.size()
                               << " sol_steps=" << n_sol_steps
                               << " rhs_steps=" << n_rhs_steps << "\n";
            }

            const int n_show = std::min(5, std::min(n_sol_steps, n_rhs_steps));
            if (n_show > 0) {
                amrex::Print() << "  [POD-PAIR] Last " << n_show
                               << " sampled pairs (idx: sol_step, rhs_step):\n";
                for (int k = n_show; k >= 1; --k) {
                    const int idx = n_sol_steps - k;
                    amrex::Print() << "    " << idx << ": "
                                   << collected_pod_solution_steps[idx] << ", "
                                   << collected_pod_rhs_steps[idx] << "\n";
                }
            }

            if (online_svd) {
                amrex::Print() << "  Incremental SVD rank: " << online_svd->getRank() << "\n";
                online_svd->printInfo();
            }
            // Finalise: extract truncated U/Σ/V from online_svd and move RHS into F_pod
            // Also builds K_pod and sets pod_active=true so the main loop
            // automatically uses POD for all subsequent steps.
            finalize_pod_basis();
        }

        // ── Dump truth solution for comparison, with step range control ──
        if ((step + 1) >= truth_output_start && (step + 1) <= truth_output_stop) {
            // All ranks must call extract_solution_profile (for MPI reduction)
            Vector<Real> t_profile = extract_solution_profile(phi_new[0], 0, POT_ID);
            
            // Only rank 0 writes the file
            if (ParallelDescriptor::MyProc() == 0) {
                std::string t_filename = amrex::Concatenate("truth_solution_", step + 1, 5) + ".txt";
                std::ofstream ofs(t_filename);
                if (ofs.is_open()) {
                    for (size_t i = 0; i < t_profile.size(); ++i) {
                        ofs << t_profile[i] << "\n";
                    }
                    ofs.close();
                }
            }

            if (!compare_output_components.empty())
            {
                for (int comp : compare_output_components)
                {
                    Vector<Real> comp_profile =
                        extract_solution_profile(phi_new[0], 0, comp);
                    if (ParallelDescriptor::MyProc() == 0)
                    {
                        std::string filename =
                            compare_truth_prefix +
                            amrex::Concatenate("", comp, 4) +
                            "_step_" + amrex::Concatenate("", step + 1, 7) +
                            ".txt";
                        std::ofstream ofs(filename);
                        if (ofs.is_open())
                        {
                            for (Real val : comp_profile)
                            {
                                ofs << val << "\n";
                            }
                            ofs.close();
                        }
                    }
                }
            }
        }

        if (used_pod_this_step)
        {
            Vector<Real> pod_profile = extract_solution_profile(phi_new[0], 0, POT_ID);
            if (ParallelDescriptor::MyProc() == 0)
            {
                std::string filename = amrex::Concatenate(
                    "pod_prediction_step_", step + 1, 5);
                if (pod_schedule_slot >= 0)
                {
                    filename += "_slot" +
                                std::to_string(static_cast<long long>(
                                    pod_schedule_slot + 1));
                }
                filename += ".txt";

                std::ofstream ofs(filename);
                if (ofs.is_open())
                {
                    for (Real val : pod_profile)
                    {
                        ofs << val << "\n";
                    }
                    ofs.close();
                } else
                {
                    amrex::Print() << "[POD] WARNING: failed to write "
                                   << filename << std::endl;
                }
            }

            if (!compare_output_components.empty())
            {
                for (int comp : compare_output_components)
                {
                    Vector<Real> comp_profile =
                        extract_solution_profile(phi_new[0], 0, comp);
                    if (ParallelDescriptor::MyProc() == 0)
                    {
                        std::string filename =
                            compare_pod_prefix +
                            amrex::Concatenate("", comp, 4) +
                            "_step_" + amrex::Concatenate("", step + 1, 7);
                        if (pod_schedule_slot >= 0)
                        {
                            filename += "_slot" +
                                        std::to_string(static_cast<long long>(
                                            pod_schedule_slot + 1));
                        }
                        filename += ".txt";

                        std::ofstream ofs(filename);
                        if (ofs.is_open())
                        {
                            for (Real val : comp_profile)
                            {
                                ofs << val << "\n";
                            }
                            ofs.close();
                        }
                    }
                }
            }
        }
        
        amrex::Print() << "===================================================="
                          "============\n";

        if (plot_time > 0)
        {
            if (plottime > plot_time)
            {
                last_plot_file_step = step + 1;
                plotfilenum++;
                WritePlotFile(plotfilenum);
                plottime = 0.0;
            }
        } else if (plot_int > 0 && (step + 1) % plot_int == 0)
        {
            last_plot_file_step = step + 1;
            plotfilenum++;
            WritePlotFile(plotfilenum);
        }

        if (chk_time > 0)
        {
            if (chktime > chk_time)
            {
                chkfilenum++;
                WriteCheckpointFile(chkfilenum);
                chktime = 0.0;
            }
        } else if (chk_int > 0 && (step + 1) % chk_int == 0)
        {
            chkfilenum++;
            WriteCheckpointFile(chkfilenum);
        }

        // Debug: force-write a checkpoint at a specific step for easier debugging.
        // Triggered by vidyut.debug_chk_step in the inputs file.
        if (debug_chk_step > 0 && (step + 1) == debug_chk_step)
        {
            amrex::Print() << "[DEBUG] Writing forced debug checkpoint at end of step "
                           << step + 1 << " (vidyut.debug_chk_step=" << debug_chk_step << ")\n";
            chkfilenum++;
            WriteCheckpointFile(chkfilenum);
        }

        if (monitor_file_int > 0 && (step + 1) % monitor_file_int == 0)
        {
            WriteMonitorFile(cur_time);
        }

        if (track_integrated_currents)
        {
            if (print_current_int > 0 && (step + 1) % print_current_int == 0)
            {
                PrintToFile("integrated_currents") << cur_time << "\t";
                for (int locs = 0; locs < ncurrent_locs; locs++)
                {
                    PrintToFile("integrated_currents")
                        << integrated_currents[locs] << "\t";
                }
                for (int locs = 0; locs < ncurrent_locs; locs++)
                {
                    PrintToFile("integrated_currents")
                        << integrated_current_areas[locs] << "\t";
                }
                PrintToFile("integrated_currents") << "\n";
            }
        }

        if (cur_time >= stop_time - 1.e-6 * dt_common) break;

        // local cleanup
        gradne_fc.clear();
        grad_fc.clear();
        expl_src.clear();
        Sborder.clear();
        Sborder_old.clear();
        phi_tmp.clear();
    }

    if (plot_int > 0 && istep[0] > last_plot_file_step)
    {
        plotfilenum++;
        WritePlotFile(plotfilenum);
        if (track_integrated_currents)
        {
            PrintToFile("integrated_currents") << cur_time << "\t";
            for (int locs = 0; locs < ncurrent_locs; locs++)
            {
                PrintToFile("integrated_currents")
                    << integrated_currents[locs] << "\t";
            }
            for (int locs = 0; locs < ncurrent_locs; locs++)
            {
                PrintToFile("integrated_currents")
                    << integrated_current_areas[locs] << "\t";
            }
            PrintToFile("integrated_currents") << "\n";
        }
    }

    // ── POD 预测汇总 ─────────────────────────────────────────────────────────
    if (pod_enabled && pod_prediction_counter > 0)
    {
        amrex::Print() << "\n[POD] ===== FINAL SUMMARY ============================\n"
                       << "[POD]   Total POD predictions executed : "
                       << pod_prediction_counter << "\n"
                       << "[POD]   Steps per period (cycle length): "
                       << pod_steps_per_period << "\n"
                       << "[POD]   Coverage of prediction cycle   : "
                       << std::fixed << std::setprecision(4)
                       << (100.0 * pod_prediction_counter /
                           std::max(1, pod_steps_per_period))
                       << " %\n"
                       << "[POD]   Full cycle predicted?          : "
                       << (pod_prediction_counter >= pod_steps_per_period
                               ? "YES"
                               : "NO  (only " + std::to_string(pod_prediction_counter) +
                                     " / " + std::to_string(pod_steps_per_period) + " steps)")
                       << "\n"
                       << "[POD] ====================================================\n";
    }

    if (phase_replace_enabled)
    {
        const int target_cycles_count =
            phase_replace_target_cycle_end_eff - phase_replace_target_cycle + 1;
        const int expected_replaced_steps =
            std::max(0, target_cycles_count * steps_per_period);

        amrex::Print() << "\n[PHASE-REPLACE] ===== FINAL SUMMARY =====================\n"
                       << "[PHASE-REPLACE] source_cycle=" << phase_replace_source_cycle
                       << " target_cycle_range=[" << phase_replace_target_cycle
                       << "," << phase_replace_target_cycle_end_eff << "]\n"
                       << "[PHASE-REPLACE] cycle_length(steps)=" << steps_per_period << "\n"
                       << "[PHASE-REPLACE] stored source phases=" << phase_store_count
                       << " / " << steps_per_period << "\n"
                       << "[PHASE-REPLACE] replaced target steps=" << phase_replace_count
                       << " / expected=" << expected_replaced_steps
                       << "\n"
                       << "[PHASE-REPLACE] missing phases during target="
                       << phase_replace_missing_count << "\n"
                       << "[PHASE-REPLACE] ==========================================\n";
    }

    amrex::Print() << "[TIMING] potential_solve_total_wall_time="
                   << std::setprecision(12) << potential_solve_time_accum
                   << " s calls=" << potential_solve_call_count << "\n";

    // Finalize potential DMDc workflow (single-potential mode) after time stepping.
    if (rhs_collection_enabled)
    {
        amrex::Print() << "\n[POT-DMDc] Finalizing potential DMDc workflow...\n";
        amrex::Print() << "[POT-DMDc] Collected snapshots: " << rhs_time_vector.size() << "\n";

        if (rhs_time_vector.size() >= 2)
        {
            export_rhs_data_to_files();
            analyze_rhs_with_dmd();

            const int n_predict = std::max(1, rhs_prediction_steps);
            predict_future_with_dmd(n_predict);
        }
        else
        {
            amrex::Print() << "[POT-DMDc] Skipping DMDc analysis/prediction: need at least 2 snapshots.\n";
        }
    }
}

