#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_VisMF.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_MLTensorOp.H>

#include <Vidyut.H>
#include <UserSources.H>
#include <Chemistry.H>
#include <UserFunctions.H>
#include <PlasmaChem.H>
#include <ProbParm.H>
#include <AMReX_MLABecLaplacian.H>
#include <HelperFuncs.H>

void Vidyut::solve_potential(
    Real current_time,
    Vector<MultiFab>& Sborder,
    amrex::Vector<int>& bc_lo,
    amrex::Vector<int>& bc_hi,
    amrex::Vector<Array<MultiFab, AMREX_SPACEDIM>>& efield_fc)
{
    BL_PROFILE("Vidyut::solve_potential()");

    // FIXME: add these as inputs
    int max_coarsening_level = linsolve_max_coarsening_level;
    int max_iter = linsolve_maxiter;
    Real ascalar = 1.0;
    Real bscalar = 1.0;
    ProbParm const* localprobparm = d_prob_parm;
    int linsolve_verbose = solver_verbose;

    amrex::GpuArray<amrex::Real, MAX_CURRENT_LOCS> int_currents = {{0.0}};
    amrex::GpuArray<amrex::Real, MAX_CURRENT_LOCS> int_current_areas = {{0.0}};
    amrex::GpuArray<int, MAX_CURRENT_LOCS> int_current_surfaces = {{0}};
    if (track_integrated_currents)
    {
        for (int i = 0; i < ncurrent_locs; i++)
        {
            int_currents[i] = integrated_currents[i];
            int_current_areas[i] = integrated_current_areas[i];
            int_current_surfaces[i] = current_loc_surfaces[i];
        }
    }

    // First initialization of MLMG solver
    LPInfo info;
    info.setAgglomeration(true);
    info.setConsolidation(true);
    info.setMaxCoarseningLevel(max_coarsening_level);

    //==================================================
    // amrex solves
    // read small a as alpha, b as beta

    //(A a - B del.(b del)) phi = f
    //
    // A and B are scalar constants
    // a and b are scalar fields
    // f is rhs
    // in this case: A=0,a=0,B=1,b=conductivity
    // note also the negative sign
    //====================================================

    // FIXME: had to adjust for constant coefficent,
    // this could be due to missing terms in the
    // intercalation reaction or sign mistakes...
    const Real tol_rel = linsolve_reltol;
    const Real tol_abs = linsolve_abstol;
    amrex::Real captured_gastemp = gas_temperature;
    amrex::Real captured_gaspres = gas_pressure;
    int userdefpot = user_defined_potential;
    int vprof = voltage_profile;
    amrex::Real vfreq = voltage_freq;
    amrex::Real vdur = voltage_dur;
    amrex::Real vcen = voltage_center;

#ifdef AMREX_USE_HYPRE
    if (use_hypre && linsolve_verbose)
    {
        amrex::Print() << "using hypre\n";
    }
#endif

    // default to inhomogNeumann since it is defaulted to flux = 0.0 anyways
    std::array<LinOpBCType, AMREX_SPACEDIM> bc_potsolve_lo = {AMREX_D_DECL(
        LinOpBCType::Robin, LinOpBCType::Robin, LinOpBCType::Robin)};

    std::array<LinOpBCType, AMREX_SPACEDIM> bc_potsolve_hi = {AMREX_D_DECL(
        LinOpBCType::Robin, LinOpBCType::Robin, LinOpBCType::Robin)};

    int mixedbc = 0;
    for (int idim = 0; idim < AMREX_SPACEDIM; idim++)
    {
        // lower side bcs
        if (bc_lo[idim] == PERBC)
        {
            bc_potsolve_lo[idim] = LinOpBCType::Periodic;
        }
        if (bc_lo[idim] == DIRCBC)
        {
            bc_potsolve_lo[idim] = LinOpBCType::Dirichlet;
        }
        if (bc_lo[idim] == HNEUBC)
        {
            bc_potsolve_lo[idim] = LinOpBCType::Neumann;
        }
        if (bc_lo[idim] == IHNEUBC)
        {
            bc_potsolve_lo[idim] = LinOpBCType::inhomogNeumann;
        }
        if (bc_lo[idim] == ROBINBC)
        {
            bc_potsolve_lo[idim] = LinOpBCType::Robin;
            mixedbc = 1;
        }
        if (bc_lo[idim] == AXISBC)
        {
            bc_potsolve_lo[idim] = LinOpBCType::Neumann;
        }

        // higher side bcs
        if (bc_hi[idim] == PERBC)
        {
            bc_potsolve_hi[idim] = LinOpBCType::Periodic;
        }
        if (bc_hi[idim] == DIRCBC)
        {
            bc_potsolve_hi[idim] = LinOpBCType::Dirichlet;
        }
        if (bc_hi[idim] == HNEUBC)
        {
            bc_potsolve_hi[idim] = LinOpBCType::Neumann;
        }
        if (bc_hi[idim] == IHNEUBC)
        {
            bc_potsolve_hi[idim] = LinOpBCType::inhomogNeumann;
        }
        if (bc_hi[idim] == ROBINBC)
        {
            bc_potsolve_hi[idim] = LinOpBCType::Robin;
            mixedbc = 1;
        }
        if (bc_hi[idim] == AXISBC)
        {
            bc_potsolve_hi[idim] = LinOpBCType::Neumann;
        }
    }

    Vector<MultiFab> potential(finest_level + 1);
    Vector<MultiFab> acoeff(finest_level + 1);
    Vector<MultiFab> solution(finest_level + 1);
    Vector<MultiFab> rhs(finest_level + 1);

    Vector<MultiFab> robin_a(finest_level + 1);
    Vector<MultiFab> robin_b(finest_level + 1);
    Vector<MultiFab> robin_f(finest_level + 1);
    Vector<iMultiFab> solvemask(finest_level + 1);

    const int num_grow = 1;

    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        potential[ilev].define(grids[ilev], dmap[ilev], 1, num_grow);
        acoeff[ilev].define(grids[ilev], dmap[ilev], 1, num_grow);
        solution[ilev].define(grids[ilev], dmap[ilev], 1, num_grow);
        rhs[ilev].define(grids[ilev], dmap[ilev], 1, num_grow);

        robin_a[ilev].define(grids[ilev], dmap[ilev], 1, num_grow);
        robin_b[ilev].define(grids[ilev], dmap[ilev], 1, num_grow);
        robin_f[ilev].define(grids[ilev], dmap[ilev], 1, num_grow);

        if (using_ib)
        {
            solvemask[ilev].define(grids[ilev], dmap[ilev], 1, 0);
            solvemask[ilev].setVal(1);
        }
    }

    if (using_ib)
    {
        set_solver_mask(solvemask, Sborder);
        linsolve_ptr.reset(new MLABecLaplacian(
            Geom(0, finest_level), boxArray(0, finest_level),
            DistributionMap(0, finest_level), GetVecOfConstPtrs(solvemask),
            info));
    } else
    {
        linsolve_ptr.reset(new MLABecLaplacian(
            Geom(0, finest_level), boxArray(0, finest_level),
            DistributionMap(0, finest_level), info));
    }

    linsolve_ptr->setMaxOrder(2);
    linsolve_ptr->setDomainBC(bc_potsolve_lo, bc_potsolve_hi);
    linsolve_ptr->setScalars(ascalar, bscalar);

    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        potential[ilev].setVal(0.0);

        // Copy (FabArray<FAB>& dst, FabArray<FAB> const& src, int srccomp,
        // int dstcomp, int numcomp, const IntVect& nghost)
        amrex::Copy(potential[ilev], Sborder[ilev], POT_ID, 0, 1, num_grow);

        rhs[ilev].setVal(0.0);
        acoeff[ilev].setVal(0.0);

        // default to homogenous Neumann
        robin_a[ilev].setVal(0.0);
        robin_b[ilev].setVal(1.0);
        robin_f[ilev].setVal(0.0);

        // Get the boundary ids
        const int* domlo_arr = geom[ilev].Domain().loVect();
        const int* domhi_arr = geom[ilev].Domain().hiVect();

        GpuArray<int, AMREX_SPACEDIM> domlo = {
            AMREX_D_DECL(domlo_arr[0], domlo_arr[1], domlo_arr[2])};
        GpuArray<int, AMREX_SPACEDIM> domhi = {
            AMREX_D_DECL(domhi_arr[0], domhi_arr[1], domhi_arr[2])};

        GpuArray<Real, AMREX_SPACEDIM> amplo = {AMREX_D_DECL(
            voltage_amp_lo[0], voltage_amp_lo[1], voltage_amp_lo[2])};
        GpuArray<Real, AMREX_SPACEDIM> amphi = {AMREX_D_DECL(
            voltage_amp_hi[0], voltage_amp_hi[1], voltage_amp_hi[2])};

        // fill cell centered diffusion coefficients and rhs
        if (do_spacechrg)
        {
            const auto dx = geom[ilev].CellSizeArray();
            auto prob_lo = geom[ilev].ProbLoArray();
            auto prob_hi = geom[ilev].ProbHiArray();
            const Box& domain = geom[ilev].Domain();

            Real time = current_time; // for GPU capture

            auto sborder_arrays = Sborder[ilev].arrays();
            auto rhs_arrays = rhs[ilev].arrays();
            amrex::ParallelFor(
                phi_new[ilev],
                [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                    auto phi_arr = sborder_arrays[nbx];
                    auto rhs_arr = rhs_arrays[nbx];

                    // include electrons
                    rhs_arr(i, j, k) = 0.0;
                    for (int sp = 0; sp < NUM_SPECIES; sp++)
                    {
                        if (amrex::Math::abs(plasmachem::get_charge(sp)) > 0)
                        {
                            rhs_arr(i, j, k) += plasmachem::get_charge(sp) *
                                                phi_arr(i, j, k, sp);
                        }
                    }
                    // why minus sign?
                    // remember del.E = rho/eps0
                    // but E= -grad phi
                    // del^2 phi = -rho/eps0
                    rhs_arr(i, j, k) *= (-ECHARGE / EPS0);

                    user_sources::add_user_potential_sources(
                        i, j, k, phi_arr, rhs_arr, prob_lo, prob_hi, dx, time,
                        *localprobparm);
                });
        }

        // average cell coefficients to faces, this includes boundary faces
        Array<MultiFab, AMREX_SPACEDIM> face_bcoeff;
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
        {
            const BoxArray& ba = amrex::convert(
                acoeff[ilev].boxArray(), IntVect::TheDimensionVector(idim));
            face_bcoeff[idim].define(ba, acoeff[ilev].DistributionMap(), 1, 0);
            face_bcoeff[idim].setVal(-1.0); // since bscalar was set to 1
        }
        // set boundary conditions
        for (MFIter mfi(phi_new[ilev], TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const auto dx = geom[ilev].CellSizeArray();
            auto prob_lo = geom[ilev].ProbLoArray();
            auto prob_hi = geom[ilev].ProbHiArray();
            const Box& domain = geom[ilev].Domain();

            Array4<Real> phi_arr = Sborder[ilev].array(mfi);
            Array4<Real> bc_arr = potential[ilev].array(mfi);

            Array4<Real> robin_a_arr = robin_a[ilev].array(mfi);
            Array4<Real> robin_b_arr = robin_b[ilev].array(mfi);
            Array4<Real> robin_f_arr = robin_f[ilev].array(mfi);

            Real time = current_time; // for GPU capture

            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
            {
                // note: bdryLo/bdryHi grabs the face indices from bx that are
                // the boundary since they are face indices, the bdry normal
                // index is 0/n+1, n is number of cells so the ghost cell index
                // at left side is i-1 while it is i on the right
                if (bx.smallEnd(idim) == domain.smallEnd(idim))
                {
                    amrex::ParallelFor(
                        amrex::bdryLo(bx, idim),
                        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                            int domend = -1;
                            amrex::Real app_voltage = get_applied_potential(
                                time, domend, vprof, amplo[idim], amphi[idim],
                                vfreq, vdur, vcen);
                            if (userdefpot == 1)
                            {
                                user_transport::potential_bc(
                                    i, j, k, idim, -1, phi_arr, bc_arr,
                                    robin_a_arr, robin_b_arr, robin_f_arr,
                                    prob_lo, prob_hi, dx, time, *localprobparm,
                                    captured_gastemp, captured_gaspres,
                                    app_voltage, int_currents,
                                    int_current_areas, int_current_surfaces);
                            } else
                            {
                                plasmachem_transport::potential_bc(
                                    i, j, k, idim, -1, phi_arr, bc_arr,
                                    robin_a_arr, robin_b_arr, robin_f_arr,
                                    prob_lo, prob_hi, dx, time, *localprobparm,
                                    captured_gastemp, captured_gaspres,
                                    app_voltage, int_currents,
                                    int_current_areas, int_current_surfaces);
                            }
                        });
                }
                if (bx.bigEnd(idim) == domain.bigEnd(idim))
                {
                    amrex::ParallelFor(
                        amrex::bdryHi(bx, idim),
                        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                            int domend = 1;
                            amrex::Real app_voltage = get_applied_potential(
                                time, domend, vprof, amplo[idim], amphi[idim],
                                vfreq, vdur, vcen);
                            if (userdefpot == 1)
                            {
                                user_transport::potential_bc(
                                    i, j, k, idim, +1, phi_arr, bc_arr,
                                    robin_a_arr, robin_b_arr, robin_f_arr,
                                    prob_lo, prob_hi, dx, time, *localprobparm,
                                    captured_gastemp, captured_gaspres,
                                    app_voltage, int_currents,
                                    int_current_areas, int_current_surfaces);
                            } else
                            {
                                plasmachem_transport::potential_bc(
                                    i, j, k, idim, +1, phi_arr, bc_arr,
                                    robin_a_arr, robin_b_arr, robin_f_arr,
                                    prob_lo, prob_hi, dx, time, *localprobparm,
                                    captured_gastemp, captured_gaspres,
                                    app_voltage, int_currents,
                                    int_current_areas, int_current_surfaces);
                            }
                        });
                }
            }
        }

        if (using_ib)
        {
            null_bcoeff_at_ib(ilev, face_bcoeff, Sborder[ilev], 1);
            amrex::Print() << "calling explicit fluxes\n";
            set_explicit_fluxes_at_ib(
                ilev, rhs[ilev], acoeff[ilev], Sborder[ilev], current_time,
                POT_ID, 0);
        }

        linsolve_ptr->setACoeffs(ilev, acoeff[ilev]);

        // set b with diffusivities
        linsolve_ptr->setBCoeffs(ilev, amrex::GetArrOfConstPtrs(face_bcoeff));

        potential[ilev].mult(1.0 / vidyut_potscale, 0, 1, num_grow);
        robin_f[ilev].mult(1.0 / vidyut_potscale, 0, 1, num_grow);

        // bc's are stored in the ghost cells of potential
        if (mixedbc)
        {
            linsolve_ptr->setLevelBC(
                ilev, &potential[ilev], &(robin_a[ilev]), &(robin_b[ilev]),
                &(robin_f[ilev]));
        } else
        {
            linsolve_ptr->setLevelBC(ilev, &potential[ilev]);
        }
    }

    MLMG mlmg(*linsolve_ptr);
    mlmg.setMaxIter(linsolve_maxiter);
    mlmg.setVerbose(linsolve_verbose);

#ifdef AMREX_USE_HYPRE
    if (use_hypre)
    {
        mlmg.setHypreOptionsNamespace("vidyut.hypre");
        mlmg.setBottomSolver(MLMG::BottomSolver::hypre);
    }
#endif

    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        solution[ilev].setVal(0.0);
        // FIXME: for some reason copying in current soln breaks the solver...
        // amrex::MultiFab::Copy(solution[ilev], potential[ilev], 0, 0, 1, 0);

        // Save a copy of the physical-unit RHS at level 0 for POD snapshot collection
        // and POD prediction.  Always kept up-to-date so pod_predict_one_step can use it.
        if (ilev == 0) {
            if (!pod_last_rhs.ok()) {
                pod_last_rhs.define(grids[0], dmap[0], 1, 0);
            }
            amrex::MultiFab::Copy(pod_last_rhs, rhs[0], 0, 0, 1, 0);
            
            // DEBUG: Print RHS statistics at the time of saving
            Real rhs_min = pod_last_rhs.min(0);
            Real rhs_max = pod_last_rhs.max(0);
            Real rhs_l2 = pod_last_rhs.norm2(0);
            amrex::Print() << "[POISSON RHS SAVED] time=" << current_time 
                          << " L2=" << rhs_l2 
                          << " min=" << rhs_min 
                          << " max=" << rhs_max << "\n";
        }

        rhs[ilev].mult(1.0 / vidyut_potscale, 0, 1, num_grow);
    }

    mlmg.solve(
        GetVecOfPtrs(solution), GetVecOfConstPtrs(rhs), tol_rel, tol_abs);

    amrex::Print() << "Solved Potential\n";

    mlmg.getGradSolution(GetVecOfArrOfPtrs(efield_fc));

    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        efield_fc[ilev][0].mult(-1.0 * vidyut_potscale, 0, 1, 0);
#if AMREX_SPACEDIM > 1
        efield_fc[ilev][1].mult(-1.0 * vidyut_potscale, 0, 1, 0);
#if AMREX_SPACEDIM == 3
        efield_fc[ilev][2].mult(-1.0 * vidyut_potscale, 0, 1, 0);
#endif
#endif

        const Array<const MultiFab*, AMREX_SPACEDIM> allgrad = {AMREX_D_DECL(
            &efield_fc[ilev][0], &efield_fc[ilev][1], &efield_fc[ilev][2])};
        average_face_to_cellcenter(phi_new[ilev], EFX_ID, allgrad);

        // Calculate the reduced electric field
        auto phi_arrays = phi_new[ilev].arrays();
        amrex::ParallelFor(
            phi_new[ilev],
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto s_arr = phi_arrays[nbx];
                RealVect Evect{AMREX_D_DECL(
                    s_arr(i, j, k, EFX_ID), s_arr(i, j, k, EFY_ID),
                    s_arr(i, j, k, EFZ_ID))};
                Real Esum = 0.0;
                amrex::Real ndens = 0.0;
                for (int sp = 0; sp < NUM_SPECIES; sp++)
                    ndens += s_arr(i, j, k, sp);
                ndens =
                    ndens -
                    s_arr(i, j, k, E_ID); // Only use heavy species denstities
                for (int dim = 0; dim < AMREX_SPACEDIM; dim++)
                    Esum += Evect[dim] * Evect[dim];
                s_arr(i, j, k, REF_ID) = (pow(Esum, 0.5) / ndens) / 1.0e-21;
            });
    }

    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        solution[ilev].mult(vidyut_potscale, 0, 1, num_grow);
        amrex::MultiFab::Copy(phi_new[ilev], solution[ilev], 0, POT_ID, 1, 0);
        
        // DEBUG: Print solution statistics after solving
        if (ilev == 0) {
            Real phi_min = phi_new[0].min(POT_ID);
            Real phi_max = phi_new[0].max(POT_ID);
            Real phi_l2 = phi_new[0].norm2(POT_ID);
            amrex::Print() << "[POISSON SOLUTION] time=" << current_time 
                          << " L2=" << phi_l2 
                          << " min=" << phi_min 
                          << " max=" << phi_max << "\n";
        }
    }

    // Store the properly scaled potential solution for SVD analysis
    // Create a temporary vector containing only the potential component
    Vector<MultiFab> potential_only(finest_level + 1);
    for (int ilev = 0; ilev <= finest_level; ilev++) {
        const BoxArray& ba = phi_new[ilev].boxArray();
        const DistributionMapping& dm = phi_new[ilev].DistributionMap();
        potential_only[ilev].define(ba, dm, 1, 0);  // Single component for potential
        amrex::MultiFab::Copy(potential_only[ilev], phi_new[ilev], POT_ID, 0, 1, 0);
    }
    store_potential_at_time(potential_only, current_time);
    collect_current_rhs_terms(current_time);

    // clean-up
    potential.clear();
    acoeff.clear();
    solution.clear();
    rhs.clear();
    solvemask.clear();

    robin_a.clear();
    robin_b.clear();
    robin_f.clear();
}

void Vidyut::update_cc_efields(Vector<MultiFab>& Sborder)
{
    BL_PROFILE("Vidyut::update_cc_efields()");
    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        const auto dx = geom[ilev].CellSizeArray();
        const int* domlo_arr = geom[ilev].Domain().loVect();
        const int* domhi_arr = geom[ilev].Domain().hiVect();

        GpuArray<int, AMREX_SPACEDIM> domlo = {
            AMREX_D_DECL(domlo_arr[0], domlo_arr[1], domlo_arr[2])};
        GpuArray<int, AMREX_SPACEDIM> domhi = {
            AMREX_D_DECL(domhi_arr[0], domhi_arr[1], domhi_arr[2])};

        auto sborder_arrays = Sborder[ilev].arrays();
        auto phi_arrays = phi_new[ilev].arrays();
        amrex::ParallelFor(
            Sborder[ilev],
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto phi_arr = phi_arrays[nbx];
                auto s_arr = sborder_arrays[nbx];

                s_arr(i, j, k, EFX_ID) = 0.0;
                s_arr(i, j, k, EFY_ID) = 0.0;
                s_arr(i, j, k, EFZ_ID) = 0.0;

                s_arr(i, j, k, EFX_ID) =
                    get_efield_alongdir(i, j, k, 0, domlo, domhi, dx, s_arr);
#if AMREX_SPACEDIM > 1
                s_arr(i, j, k, EFY_ID) =
                    get_efield_alongdir(i, j, k, 1, domlo, domhi, dx, s_arr);
#if AMREX_SPACEDIM == 3
                s_arr(i, j, k, EFZ_ID) =
                    get_efield_alongdir(i, j, k, 2, domlo, domhi, dx, s_arr);
#endif
#endif
                phi_arr(i, j, k, EFX_ID) = s_arr(i, j, k, EFX_ID);
                phi_arr(i, j, k, EFY_ID) = s_arr(i, j, k, EFY_ID);
                phi_arr(i, j, k, EFZ_ID) = s_arr(i, j, k, EFZ_ID);

                RealVect Evect{AMREX_D_DECL(
                    s_arr(i, j, k, EFX_ID), s_arr(i, j, k, EFY_ID),
                    s_arr(i, j, k, EFZ_ID))};
                amrex::Real ndens = 0.0;
                amrex::Real Esum = 0.0;
                for (int sp = 0; sp < NUM_SPECIES; sp++)
                    ndens += s_arr(i, j, k, sp);
                for (int dim = 0; dim < AMREX_SPACEDIM; dim++)
                    Esum += Evect[dim] * Evect[dim];
                s_arr(i, j, k, REF_ID) = (pow(Esum, 0.5) / ndens) / 1.0e-21;
                phi_arr(i, j, k, REF_ID) = s_arr(i, j, k, REF_ID);
            });
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// POD Pure Prediction Mode (without MLMG solver)
// ═══════════════════════════════════════════════════════════════════════════

void Vidyut::pod_predict_potential_and_efield(
    Real current_time,
    Vector<MultiFab>& Sborder,
    amrex::Vector<int>& bc_lo,
    amrex::Vector<int>& bc_hi,
    amrex::Vector<Array<MultiFab, AMREX_SPACEDIM>>& efield_fc)
{
    BL_PROFILE("Vidyut::pod_predict_potential_and_efield()");

    ProbParm const* localprobparm = d_prob_parm;
    const int finest_level = 0; // Assuming single level for now
    const int num_grow = 1;

    // Step 1: Build RHS from current species densities
    Vector<MultiFab> rhs(finest_level + 1);
    rhs[finest_level].define(grids[finest_level], dmap[finest_level], 1, num_grow);
    rhs[finest_level].setVal(0.0);

    const auto prob_lo = Geom(finest_level).ProbLoArray();
    const auto prob_hi = Geom(finest_level).ProbHiArray();
    const auto dx = Geom(finest_level).CellSizeArray();
    Real time = current_time;

    // Build RHS exactly like in solve_potential
    {
        auto sborder_arrays = Sborder[finest_level].arrays();
        auto rhs_arrays = rhs[finest_level].arrays();
        amrex::ParallelFor(
            phi_new[finest_level],
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto phi_arr = sborder_arrays[nbx];
                auto rhs_arr = rhs_arrays[nbx];

                // Build charge density from species
                rhs_arr(i, j, k) = 0.0;
                for (int sp = 0; sp < NUM_SPECIES; sp++)
                {
                    if (amrex::Math::abs(plasmachem::get_charge(sp)) > 0)
                    {
                        rhs_arr(i, j, k) += plasmachem::get_charge(sp) *
                                            phi_arr(i, j, k, sp);
                    }
                }
                rhs_arr(i, j, k) *= (-ECHARGE / EPS0);

                user_sources::add_user_potential_sources(
                    i, j, k, phi_arr, rhs_arr, prob_lo, prob_hi, dx, time,
                    *localprobparm);
            });
    }

    // Save RHS for POD training/prediction  
    if (pod_last_rhs.ok()) {
        amrex::MultiFab::Copy(pod_last_rhs, rhs[0], 0, 0, 1, 0);
    }

    // Scale RHS for POD (same as in solve_potential)
    rhs[finest_level].mult(1.0 / vidyut_potscale, 0, 1, num_grow);

    // Step 2: POD prediction based on current RHS
    if (pod_last_rhs.ok()) {
        pod_predict_one_step(pod_last_rhs);
        amrex::Print() << "[POD] Predicted potential using pure POD (no MLMG)\n";
    }

    // Step 3 & 4: Compute cell-centered E field and REF using the same stencil as
    // the MLMG path. In solve_potential(), getGradSolution() + average_face_to_cellcenter
    // is mathematically equivalent to a 2nd-order central difference (interior) and
    // 2nd-order one-sided difference (boundaries) on the physical potential — exactly
    // what get_efield_alongdir() implements.
    //
    // NOTE: pod_predict_one_step() writes the PHYSICAL potential (in Volts) into
    // phi_new[POT_ID], so no vidyut_potscale factor is needed here.
    // The old compute_efield_from_potential_gradient() erroneously multiplied by
    // vidyut_potscale on top of the already-unscaled potential.

    // Sync the POD-predicted physical potential from phi_new into Sborder so that
    // get_efield_alongdir() (which reads from Sborder[POT_ID]) sees the new values.
    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        amrex::MultiFab::Copy(Sborder[ilev], phi_new[ilev], POT_ID, POT_ID, 1, 0);
    }

    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        const auto dx = geom[ilev].CellSizeArray();
        const int* domlo_arr = geom[ilev].Domain().loVect();
        const int* domhi_arr = geom[ilev].Domain().hiVect();
        GpuArray<int, AMREX_SPACEDIM> domlo = {
            AMREX_D_DECL(domlo_arr[0], domlo_arr[1], domlo_arr[2])};
        GpuArray<int, AMREX_SPACEDIM> domhi = {
            AMREX_D_DECL(domhi_arr[0], domhi_arr[1], domhi_arr[2])};

        auto sborder_arrays = Sborder[ilev].arrays();
        auto phi_arrays     = phi_new[ilev].arrays();

        amrex::ParallelFor(
            phi_new[ilev],
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto s_arr   = sborder_arrays[nbx]; // read POT_ID from updated Sborder
                auto phi_arr = phi_arrays[nbx];     // write EFX/EFY/EFZ/REF to phi_new

                // 2nd-order central (interior) / one-sided (boundary) — same as MLMG
                phi_arr(i, j, k, EFX_ID) =
                    get_efield_alongdir(i, j, k, 0, domlo, domhi, dx, s_arr);
#if AMREX_SPACEDIM > 1
                phi_arr(i, j, k, EFY_ID) =
                    get_efield_alongdir(i, j, k, 1, domlo, domhi, dx, s_arr);
#if AMREX_SPACEDIM == 3
                phi_arr(i, j, k, EFZ_ID) =
                    get_efield_alongdir(i, j, k, 2, domlo, domhi, dx, s_arr);
#endif
#endif
                RealVect Evect{AMREX_D_DECL(
                    phi_arr(i, j, k, EFX_ID),
                    phi_arr(i, j, k, EFY_ID),
                    phi_arr(i, j, k, EFZ_ID))};
                Real Esum  = 0.0;
                Real ndens = 0.0;
                for (int sp = 0; sp < NUM_SPECIES; sp++)
                    ndens += phi_arr(i, j, k, sp);
                ndens = ndens - phi_arr(i, j, k, E_ID); // heavy species only
                for (int dim = 0; dim < AMREX_SPACEDIM; dim++)
                    Esum += Evect[dim] * Evect[dim];
                phi_arr(i, j, k, REF_ID) = (pow(Esum, 0.5) / ndens) / 1.0e-21;
            });

    }

    // Step 5: Compute face-centred efield_fc from the POD-predicted potential.
    //
    // ROOT CAUSE OF ORIGINAL CRASH: phi_new is defined with nghost=0 in
    // MakeNewLevelFromScratch.  This means:
    //   - FillBoundary on phi_new is a no-op (no ghost cell storage exists).
    //   - The manual ghost-cell writes (phi_arr(ilo-1,...) = v_lo, etc.) were
    //     out-of-bounds writes — undefined behaviour, corrupting adjacent memory.
    //   - compute_efield_from_potential_gradient reading phi_arr(i-1,...) at
    //     boundary faces accessed out-of-bounds garbage, producing |E| ~ 318 MV/m.
    //
    // FIX: build a local phi_tmp with nghost=1 that holds only the POT_ID data.
    //   (a) Copy POD-predicted valid-cell phi into phi_tmp (component 0).
    //   (b) FillBoundary: propagates phi across MPI / periodic ghost cells.
    //   (c) Manual Dirichlet for physical domain boundaries (same logic as before,
    //       but now phi_arr(-1,...) and phi_arr(ihi+1,...) are in-bounds).
    //   (d) Compute efield_fc from phi_tmp's component 0 (not POT_ID).
    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        // (a) phi_tmp: single component, 1 ghost cell — properly allocated.
        MultiFab phi_tmp(phi_new[ilev].boxArray(),
                         phi_new[ilev].DistributionMap(), 1, 1);
        phi_tmp.setVal(0.0);
        MultiFab::Copy(phi_tmp, phi_new[ilev], POT_ID, 0, 1, 0); // valid cells

        // (b) Fill MPI / periodic ghost cells (phi_tmp.nGrow() == 1 → works).
        phi_tmp.FillBoundary(0, 1, geom[ilev].periodicity());

        // (c) Dirichlet ghost cells at physical domain boundaries.
        const auto dom = geom[ilev].Domain();
        const int ilo  = dom.smallEnd(0);
        const int ihi  = dom.bigEnd(0);

        const int   vprof_l = voltage_profile;
        const Real  vfreq_l = voltage_freq;
        const Real  vdur_l  = voltage_dur;
        const Real  vcen_l  = voltage_center;
        const Real  v_lo    = get_applied_potential(
            current_time, -1, vprof_l,
            voltage_amp_lo[0], voltage_amp_hi[0], vfreq_l, vdur_l, vcen_l);
        const Real  v_hi    = get_applied_potential(
            current_time, +1, vprof_l,
            voltage_amp_lo[0], voltage_amp_hi[0], vfreq_l, vdur_l, vcen_l);

        for (MFIter mfi(phi_tmp); mfi.isValid(); ++mfi)
        {
            const Box& vbox      = mfi.validbox();
            Array4<Real> phi_arr = phi_tmp.array(mfi); // component 0, nghost=1

            if (vbox.smallEnd(0) == ilo)
            {
                // Ghost cell at i = ilo-1 (in-bounds now that nghost=1).
                Box glo = amrex::adjCellLo(vbox, 0, 1);
                amrex::ParallelFor(glo,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        phi_arr(i, j, k) = v_lo;
                    });
            }
            if (vbox.bigEnd(0) == ihi)
            {
                // Ghost cell at i = ihi+1 (in-bounds now that nghost=1).
                Box ghi = amrex::adjCellHi(vbox, 0, 1);
                amrex::ParallelFor(ghi,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        phi_arr(i, j, k) = v_hi;
                    });
            }
        }

        // (d) Compute face-centred E = -grad(phi_tmp) using the ghost-filled temp.
        //     All accesses phi_arr(i-1,...) are now guaranteed in-bounds.
        compute_efield_from_potential_gradient(phi_tmp, efield_fc[ilev]);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Numerical gradient computation for POD-predicted potential
//
// phi_pot  — single-component (comp 0) MultiFab with nghost >= 1, containing
//             the physical potential in Volts with ghost cells already filled
//             (MPI exchange + Dirichlet BCs).
// efield_fc_lev — Array<MultiFab, AMREX_SPACEDIM> for one AMR level.
// ═══════════════════════════════════════════════════════════════════════════

void Vidyut::compute_efield_from_potential_gradient(
    amrex::MultiFab& phi_pot,
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& efield_fc_lev)
{
    BL_PROFILE("Vidyut::compute_efield_from_potential_gradient()");

    // phi_pot must have at least 1 ghost cell so that face stencils accessing
    // phi(i-1,...) or phi(j-1,...) are always in-bounds.
    AMREX_ASSERT(phi_pot.nGrow() >= 1);

    // Infer level from phi_pot's geometry (single-level assumption).
    const int ilev = 0;
    const auto dx = Geom(ilev).CellSizeArray();

    // phi_pot is component 0 (single-component).
    auto phi_arrays = phi_pot.const_arrays();

    // X-direction face-centered electric field
    {
        auto efx_arrays = efield_fc_lev[0].arrays();

        amrex::ParallelFor(efield_fc_lev[0],
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto phi_arr = phi_arrays[nbx];
                auto efx_arr = efx_arrays[nbx];

                // -dφ/dx at face i.  phi_arr(i-1,...) is always in-bounds
                // because phi_pot has nghost >= 1.
                efx_arr(i, j, k) = -(phi_arr(i, j, k) - phi_arr(i-1, j, k)) / dx[0];
            });
    }

#if AMREX_SPACEDIM > 1
    // Y-direction face-centered electric field
    {
        auto efy_arrays = efield_fc_lev[1].arrays();

        amrex::ParallelFor(efield_fc_lev[1],
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto phi_arr = phi_arrays[nbx];
                auto efy_arr = efy_arrays[nbx];

                efy_arr(i, j, k) = -(phi_arr(i, j, k) - phi_arr(i, j-1, k)) / dx[1];
            });
    }

#if AMREX_SPACEDIM == 3
    // Z-direction face-centered electric field
    {
        auto efz_arrays = efield_fc_lev[2].arrays();

        amrex::ParallelFor(efield_fc_lev[2],
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto phi_arr = phi_arrays[nbx];
                auto efz_arr = efz_arrays[nbx];

                efz_arr(i, j, k) = -(phi_arr(i, j, k) - phi_arr(i, j, k-1)) / dx[2];
            });
    }
#endif
#endif
}
