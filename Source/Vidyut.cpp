#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_VisMF.H>
#include <AMReX_PhysBCFunct.H>
#include <Prob.H>
#include <Vidyut.H>
#include <Tagging.H>
#include <Chemistry.H>
#include <PlasmaChem.H>
#include <ProbParm.H>
#include <stdio.h>
#include <VarDefines.H>
#include <UserFunctions.H>
#include <HelperFuncs.H>
#include <iomanip>
#include <fstream>
#include <IncrementalSVD.H>

// LAPACK函数声明
extern "C" {
    void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n,
                 double* a, const int* lda, double* s, double* u, const int* ldu,
                 double* vt, const int* ldvt, double* work, const int* lwork, int* info);
    
    void dgesv_(const int* n, const int* nrhs, double* a, const int* lda,
                int* ipiv, double* b, const int* ldb, int* info);
}

using namespace amrex;

ProbParm* Vidyut::h_prob_parm = nullptr;
ProbParm* Vidyut::d_prob_parm = nullptr;

// constructor - reads in parameters from inputs file
//             - sizes multilevel arrays and data structures
//             - initializes BCRec boundary condition object
Vidyut::Vidyut()
{
    ReadParameters();
    h_prob_parm = new ProbParm{};
    d_prob_parm = (ProbParm*)The_Arena()->alloc(sizeof(ProbParm));
    amrex_probinit(*h_prob_parm, *d_prob_parm);

    plasma_param_names.resize(NUM_PLASMAVARS);
    plasma_param_names[0] = "Electron_energy";
    plasma_param_names[1] = "Electron_Temp";
    plasma_param_names[2] = "Potential";
    plasma_param_names[3] = "Efieldx";
    plasma_param_names[4] = "Efieldy";
    plasma_param_names[5] = "Efieldz";
    plasma_param_names[6] = "Electron_Jheat";
    plasma_param_names[7] = "Electron_inelasticHeat";
    plasma_param_names[8] = "Electron_elasticHeat";
    plasma_param_names[9] = "ReducedEF";
    plasma_param_names[10] = "SurfaceCharge";
    plasma_param_names[11] = "PhotoIon_Src";
    plasma_param_names[12] = "cellmask";
    plasma_param_names[13] = "Ecurden_X";
    plasma_param_names[14] = "Ecurden_Y";
    plasma_param_names[15] = "Ecurden_Z";
    plasma_param_names[16] = "Icurden_X";
    plasma_param_names[17] = "Icurden_Y";
    plasma_param_names[18] = "Icurden_Z";

    allvarnames.resize(NVAR);
    for (int i = 0; i < NUM_SPECIES; i++)
    {
        allvarnames[i] = plasmachem::specnames[i];
    }
    for (int i = 0; i < NUM_PLASMAVARS; i++)
    {
        allvarnames[i + NUM_SPECIES] = plasma_param_names[i];
    }

    int nlevs_max = max_level + 1;

    istep.resize(nlevs_max, 0);
    nsubsteps.resize(nlevs_max, 1);
    for (int lev = 1; lev <= max_level; ++lev)
    {
        nsubsteps[lev] = MaxRefRatio(lev - 1);
    }

    t_new.resize(nlevs_max, 0.0);
    t_old.resize(nlevs_max, -1.e100);
    dt.resize(nlevs_max, 1.e100);

    for (int lev = 0; lev < nlevs_max; lev++)
    {
        dt[lev] = fixed_dt;
    }

    phi_new.resize(nlevs_max);
    phi_old.resize(nlevs_max);

    ParmParse pp("vidyut");
    pp.queryarr("pot_bc_lo", pot_bc_lo, 0, AMREX_SPACEDIM);
    pp.queryarr("pot_bc_hi", pot_bc_hi, 0, AMREX_SPACEDIM);

    pp.queryarr("eden_bc_lo", eden_bc_lo, 0, AMREX_SPACEDIM);
    pp.queryarr("eden_bc_hi", eden_bc_hi, 0, AMREX_SPACEDIM);

    pp.queryarr("eenrg_bc_lo", eenrg_bc_lo, 0, AMREX_SPACEDIM);
    pp.queryarr("eenrg_bc_hi", eenrg_bc_hi, 0, AMREX_SPACEDIM);

    pp.queryarr("ion_bc_lo", ion_bc_lo, 0, AMREX_SPACEDIM);
    pp.queryarr("ion_bc_hi", ion_bc_hi, 0, AMREX_SPACEDIM);

    pp.queryarr("neutral_bc_lo", neutral_bc_lo, 0, AMREX_SPACEDIM);
    pp.queryarr("neutral_bc_hi", neutral_bc_hi, 0, AMREX_SPACEDIM);

    pp.queryarr("photoion_bc_lo", photoion_bc_lo, 0, AMREX_SPACEDIM);
    pp.queryarr("photoion_bc_hi", photoion_bc_hi, 0, AMREX_SPACEDIM);

    // foextrap all states as bcs imposed
    // through linear solver
    bcspec.resize(NVAR);
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
    {

        int bctype =
            (geom[0].isPeriodic(idim)) ? BCType::int_dir : BCType::foextrap;

        for (int sp = 0; sp < NVAR; sp++)
        {
            bcspec[sp].setLo(idim, bctype);
            bcspec[sp].setHi(idim, bctype);
        }
    }

    // Find the electron index, throw error if not found
    int E_idx = (plasmachem::find_id("E") != -1)    ? plasmachem::find_id("E")
                : (plasmachem::find_id("E-") != -1) ? plasmachem::find_id("E-")
                : (plasmachem::find_id("e") != -1)  ? plasmachem::find_id("e")
                                                    : plasmachem::find_id("e-");

    if (E_idx != -1)
    {
        E_IDX = E_idx;
    } else
    {
        amrex::Abort("Electron not found in chemistry mechanism!\n");
    }

    if (multicompsolves)
    {
        if (using_ib)
        {
            amrex::Print() << "cannot solve multiple components together "
                              "because of single component acoeff**\n";
            amrex::Print()
                << "comp_ion_chunks and comp_neutral_chunks set to 1***\n";
            comp_ion_chunks = 1;
            comp_neutral_chunks = 1;
        }

        if (ion_bc_lo[0] == ROBINBC || ion_bc_hi[0] == ROBINBC
#if AMREX_SPACEDIM > 1
            || ion_bc_lo[1] == ROBINBC || ion_bc_lo[1] == ROBINBC
#if AMREX_SPACEDIM == 3
            || ion_bc_lo[2] == ROBINBC || ion_bc_lo[2] == ROBINBC
#endif
#endif
        )
        {
            amrex::Print()
                << "cannot do multicomponent solves with Robin BC for ions**\n";
            amrex::Print() << "comp_ion_chunks set to 1***\n";
            comp_ion_chunks = 1;
        }

        if (neutral_bc_lo[0] == ROBINBC || neutral_bc_hi[0] == ROBINBC
#if AMREX_SPACEDIM > 1
            || neutral_bc_lo[1] == ROBINBC || neutral_bc_lo[1] == ROBINBC
#if AMREX_SPACEDIM == 3
            || neutral_bc_lo[2] == ROBINBC || neutral_bc_lo[2] == ROBINBC
#endif
#endif
        )
        {
            amrex::Print() << "cannot do multicomponent solves with Robin BC "
                              "for neutrals**\n";
            amrex::Print() << "comp_neutral_chunks set to 1***\n";
            comp_neutral_chunks = 1;
        }
    }

    if (using_ib && track_surf_charge)
    {
        amrex::Print()
            << "**Warning: Surface charge on IB not implemented***\n";
        amrex::Print()
            << "**Surface charge on physical boundaries will be tracked***\n";
    }

    // Check inputs for axisymmetric geometry
    // only needed if one boundary is at r=0 and
    // the user will set the condition accordingly
    /*if(geom[0].IsRZ()){
        if(AMREX_SPACEDIM != 2) amrex::Abort("AMREX_SPACEDIM should be 2 for
    axisymmetric coordinates");
        // Axisymmetric implementation assumes x-low boundary is the axis of
    symmatry if(pot_bc_lo[0] != HNEUBC || eden_bc_lo[0] != HNEUBC ||
    ion_bc_lo[0] != HNEUBC || neutral_bc_lo[0] != HNEUBC
           || eenrg_bc_lo[0] != HNEUBC || photoion_bc_lo[0] != HNEUBC)
        {
            if(pot_bc_lo[0] != AXISBC || eden_bc_lo[0] != AXISBC || ion_bc_lo[0]
    != AXISBC
               || neutral_bc_lo[0] != AXISBC || eenrg_bc_lo[0] != AXISBC ||
    photoion_bc_lo[0] != AXISBC)
            {
                amrex::Abort("All x_lo boundaries must be Homogenous Neumann
    (equal to 2) or axis (equal to 5)");
            }
        }
    }*/
}

Vidyut::~Vidyut()
{
    delete h_prob_parm;
    The_Arena()->free(d_prob_parm);
}
// initializes multilevel data
void Vidyut::InitData()
{
    BL_PROFILE("Vidyut::InitData()");
    ProbParm* localprobparm = d_prob_parm;

    if (restart_chkfile == "")
    {
        // start simulation from the beginning
        const Real time = 0.0;
        InitFromScratch(time);
        AverageDown();

        if (chk_int > 0 || chk_time > 0.0)
        {
            WriteCheckpointFile(0);
        }

    } else
    {
        // restart from a checkpoint
        ReadCheckpointFile();
    }

    if (plot_int > 0 || plot_time > 0.0)
    {
        WritePlotFile(
            amrex::Math::floor(amrex::Real(istep[0]) / amrex::Real(plot_int)));
    }
    if (monitor_file_int > 0)
    {
        WriteMonitorFile(0.0);
    }
    
    // Initialize SVD analysis with default parameters
    init_potential_svd_analysis(100, 1e-15); // max_rank=100, tolerance=1e-15 for more modes
    
    // Set SVD start step from input parameters (will be set later in readParameters)
    // This is just a default that will be overridden
}

// tag all cells for refinement
// overrides the pure virtual function in AmrCore
void Vidyut::ErrorEst(int lev, TagBoxArray& tags, Real time, int ngrow)
{
    BL_PROFILE("Vidyut::ErrorEst()");
    static bool first = true;

    // only do this during the first call to ErrorEst
    if (first)
    {
        first = false;
        ParmParse pp("vidyut");
        if (pp.contains("tagged_vars"))
        {
            int nvars = pp.countval("tagged_vars");
            refine_phi.resize(nvars);
            refine_phigrad.resize(nvars);
            refine_phi_comps.resize(nvars);
            std::string varname;
            for (int i = 0; i < nvars; i++)
            {
                pp.get("tagged_vars", varname, i);
                pp.get((varname + "_refine").c_str(), refine_phi[i]);
                pp.get((varname + "_refinegrad").c_str(), refine_phigrad[i]);

                int spec_id = plasmachem::find_id(varname);
                if (spec_id == -1)
                {
                    int varname_id = -1;
                    auto it = std::find(
                        plasma_param_names.begin(), plasma_param_names.end(),
                        varname);
                    if (it != plasma_param_names.end())
                    {
                        varname_id = it - plasma_param_names.begin();
                    }

                    if (varname_id == -1)
                    {
                        Print() << "Variable name:" << varname
                                << " not found for tagging\n";
                        amrex::Abort("Invalid tagging variable");
                    } else
                    {
                        refine_phi_comps[i] = varname_id + NUM_SPECIES;
                    }
                } else
                {
                    refine_phi_comps[i] = spec_id;
                }
            }
        }
    }

    if (refine_phi.size() == 0) return;

    //    const int clearval = TagBox::CLEAR;
    const int tagval = TagBox::SET;

    const MultiFab& state = phi_new[lev];
    MultiFab Sborder(grids[lev], dmap[lev], state.nComp(), 1);
    FillPatch(lev, time, Sborder, 0, Sborder.nComp());

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
        auto sb_arrays = Sborder.arrays();
        auto tags_arrays = tags.arrays();

        amrex::Real* refine_phi_dat = refine_phi.data();
        amrex::Real* refine_phigrad_dat = refine_phigrad.data();
        int* refine_phi_comps_dat = refine_phi_comps.data();
        int ntagged_comps = refine_phi_comps.size();

        amrex::ParallelFor(
            Sborder,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto statefab = sb_arrays[nbx];
                auto tagfab = tags_arrays[nbx];
                state_based_refinement(
                    i, j, k, tagfab, statefab, refine_phi_dat,
                    refine_phi_comps_dat, ntagged_comps, tagval);
            });

        amrex::ParallelFor(
            Sborder,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto statefab = sb_arrays[nbx];
                auto tagfab = tags_arrays[nbx];
                stategrad_based_refinement(
                    i, j, k, tagfab, statefab, refine_phigrad_dat,
                    refine_phi_comps_dat, ntagged_comps, tagval);
            });
    }
}

// read in some parameters from inputs file
void Vidyut::ReadParameters()
{
    BL_PROFILE("Vidyut::ReadParameters()");
    {
        ParmParse
            pp; // Traditionally, max_step and stop_time do not have prefix.
        pp.query("max_step", max_step);
        pp.query("stop_time", stop_time);
    }

    {
        ParmParse pp("amr"); // Traditionally, these have prefix, amr.
        pp.query("regrid_int", regrid_int);
        pp.query("plot_file", plot_file);
        pp.query("plot_int", plot_int);
        plot_int_old = plot_int;
        pp.query("plot_int_old", plot_int_old);
        pp.query("plot_time", plot_time);
        pp.query("chk_file", chk_file);
        pp.query("chk_int", chk_int);
        chk_int_old = chk_int;
        pp.query("chk_int_old", chk_int_old);
        pp.query("chk_time", chk_time);
        pp.query("restart", restart_chkfile);
    }

    {
        ParmParse pp("vidyut");

        pp.query("dt", fixed_dt);
        pp.query("adaptive_dt", adaptive_dt);
        if (adaptive_dt)
        {
            pp.query("advective_cfl", advective_cfl);
            pp.query("diffusive_cfl", diffusive_cfl);
            pp.query("dielectric_cfl", dielectric_cfl);
            pp.query("dt_min", dt_min);
            pp.query("dt_max", dt_max);
            pp.query("adaptive_dt_delay", adaptive_dt_delay);
            pp.query("dt_stretch", dt_stretch);
        }

        // Truth solution output control
        pp.query("truth_output_start", truth_output_start);
        pp.query("truth_output_stop", truth_output_stop);
        pp.query("compare_output_enable", compare_output_enable);
        pp.query("compare_output_all_species", compare_output_all_species);
        pp.query(
            "compare_output_include_potential", compare_output_include_potential);
        pp.query("compare_truth_prefix", compare_truth_prefix);
        pp.query("compare_pod_prefix", compare_pod_prefix);
        pp.query("phase_replace_potential_enable", phase_replace_potential_enable);
        pp.query("phase_replace_source_cycle", phase_replace_source_cycle);
        pp.query("phase_replace_target_cycle", phase_replace_target_cycle);
        pp.query("phase_replace_target_cycle_end", phase_replace_target_cycle_end);
        pp.query(
            "phase_replace_skip_potential_solve",
            phase_replace_skip_potential_solve);
        compare_species_ids.clear();
        pp.queryarr("compare_species_ids", compare_species_ids);

        if (compare_output_enable)
        {
            amrex::Print() << "[COMPARE] Extra profile output enabled." << std::endl;
            amrex::Print() << "[COMPARE] all_species="
                           << compare_output_all_species
                           << " include_potential="
                           << compare_output_include_potential << std::endl;
            amrex::Print() << "[COMPARE] truth_prefix=" << compare_truth_prefix
                           << " pod_prefix=" << compare_pod_prefix
                           << std::endl;
            if (!compare_output_all_species)
            {
                amrex::Print() << "[COMPARE] compare_species_ids: ";
                if (compare_species_ids.empty())
                {
                    amrex::Print() << "(empty)";
                } else
                {
                    for (int sid : compare_species_ids)
                    {
                        amrex::Print() << sid << " ";
                    }
                }
                amrex::Print() << std::endl;
            }
        }

        if (phase_replace_potential_enable)
        {
            int target_cycle_end = phase_replace_target_cycle_end;
            if (target_cycle_end <= 0)
            {
                target_cycle_end = phase_replace_target_cycle;
            }
            amrex::Print() << "[PHASE-REPLACE] Potential replacement enabled."
                           << " source_cycle=" << phase_replace_source_cycle
                           << " target_cycle_range=[" << phase_replace_target_cycle
                           << "," << target_cycle_end << "]"
                           << " skip_potential_solve="
                           << phase_replace_skip_potential_solve
                           << std::endl;
        }

        pp.query("linsolve_reltol", linsolve_reltol);
        pp.query("linsolve_abstol", linsolve_abstol);
        pp.query("linsolve_bot_reltol", linsolve_bot_reltol);
        pp.query("linsolve_bot_abstol", linsolve_bot_abstol);

        pp.query("linsolve_num_pre_smooth", linsolve_num_pre_smooth);
        pp.query("linsolve_num_post_smooth", linsolve_num_post_smooth);
        pp.query("linsolve_num_final_smooth", linsolve_num_final_smooth);
        pp.query("linsolve_num_bottom_smooth", linsolve_num_bottom_smooth);

        pp.query("linsolve_maxiter", linsolve_maxiter);
        pp.query(
            "linsolve_max_coarsening_level", linsolve_max_coarsening_level);
        pp.query("bound_specden", bound_specden);
        pp.query("min_species_density", min_species_density);
        pp.query("min_electron_density", min_electron_density);
        pp.query("min_electron_temp", min_electron_temp);
        pp.query("elecenergy_solve", elecenergy_solve);
        pp.query("using_LFA", using_LFA);
        pp.query("hyp_order", hyp_order);
        pp.query("do_reactions", do_reactions);
        pp.query("do_transport", do_transport);
        pp.query("do_spacechrg", do_spacechrg);
        pp.query("user_defined_potential", user_defined_potential);
        pp.query("user_defined_species", user_defined_species);
        pp.query("user_defined_vel", user_defined_vel);
        pp.query("do_bg_reactions", do_bg_reactions);
        pp.query("do_photoionization", do_photoionization);
        pp.query("photoion_ID", photoion_ID);
        pp.query("multicompsolves", multicompsolves);
        pp.query("comp_ion_chunks", comp_ion_chunks);
        pp.query("comp_neutral_chunks", comp_neutral_chunks);

        pp.query("gas_temperature", gas_temperature);
        pp.query("gas_pressure", gas_pressure);
        bg_specid_list.resize(0);
        pp.queryarr("bg_species_ids", bg_specid_list);

        pp.query("weno_scheme", weno_scheme);
        pp.query("track_surf_charge", track_surf_charge);
        pp.query("solver_verbose", solver_verbose);
        pp.query("evolve_verbose", evolve_verbose);
        pp.query("track_current_den", track_current_den);

        if (hyp_order == 1) // first order upwind
        {
            ngrow_for_fillpatch = 1;
        } else if (hyp_order == 2) // second-order flux limited
        {
            ngrow_for_fillpatch = 2;
        } else if (hyp_order == 5) // weno 5
        {
            ngrow_for_fillpatch = 3;
            // amrex::Abort("hyp_order 5 not implemented yet");
        } else
        {
            amrex::Abort("Specified hyp_order not implemented yet");
        }

        // Voltage options
        pp.query("voltage_profile", voltage_profile);
        pp.queryarr("voltage_amp_lo", voltage_amp_lo, 0, AMREX_SPACEDIM);
        pp.queryarr("voltage_amp_hi", voltage_amp_hi, 0, AMREX_SPACEDIM);
        if (voltage_profile == 1)
        {
            pp.get("voltage_freq", voltage_freq);
        } else if (voltage_profile == 2)
        {
            pp.get("voltage_dur", voltage_dur);
            pp.get("voltage_center", voltage_center);
        }

        pp.query("monitor_file_int", monitor_file_int);
        pp.query("num_timestep_correctors", num_timestep_correctors);
        pp.query("floor_jh", floor_jh);

        Vector<int> scaling_specid_list;
        Vector<amrex::Real> scale_value_list;
        pp.queryarr("scaling_species_ids", scaling_specid_list);
        pp.queryarr("scale_values", scale_value_list);
        pp.query("potential_scale", vidyut_potscale);
        pp.query("elecenergy_scale", vidyut_eescale);
        pp.query("time_scale", vidyut_timescale);

        if (scaling_specid_list.size() != scale_value_list.size())
        {
            amrex::Print() << "scaling lists dont have the same length\n";
            amrex::Abort();
        }
        for (int i = 0; i < NUM_SPECIES; i++)
        {
            vidyut_specscales[i] = 1.0;
        }
        for (int i = 0; i < scaling_specid_list.size(); i++)
        {
            vidyut_specscales[scaling_specid_list[i]] = scale_value_list[i];
        }

#ifdef AMREX_USE_HYPRE
        pp.query("use_hypre", use_hypre);
#endif
        pp.query("using_ib", using_ib);

        if (using_ib)
        {
            ngrow_for_fillpatch = 3;
        }

        pp.query("track_integrated_currents", track_integrated_currents);
        pp.query("debug_chk_step", debug_chk_step);
        if (track_integrated_currents)
        {

            print_current_int = plot_int;
            pp.query("print_current_int", print_current_int);
            Vector<int> current_loc_surfaces_vec;
            pp.queryarr("current_loc_surfaces", current_loc_surfaces_vec);
            ncurrent_locs = current_loc_surfaces_vec.size();

            if (ncurrent_locs > MAX_CURRENT_LOCS)
            {
                amrex::Print()
                    << "ncurrent locs is greater than maximum allowed ("
                    << MAX_CURRENT_LOCS << ")\n";
                amrex::Abort("Reduce the number of ncurrent locs\n");
            }

            for (int i = 0; i < ncurrent_locs; i++)
            {
                current_loc_surfaces[i] = current_loc_surfaces_vec[i];
            }
        }
        
        // Online incremental SVD parameters
        use_online_incremental_svd = false;
        pp.query("use_online_incremental_svd", use_online_incremental_svd);
        
        online_svd_max_rank = 50;
        pp.query("online_svd_max_rank", online_svd_max_rank);
        
        online_svd_tolerance = 1e-12;
        pp.query("online_svd_tolerance", online_svd_tolerance);
        
        // SVD start step parameter
        int svd_start_step = 5;  // Default value
        pp.query("potential_svd_start_step", svd_start_step);
        
        if (use_online_incremental_svd) {
            amrex::Print() << "Online Incremental SVD enabled:" << std::endl;
            amrex::Print() << "  Max rank: " << online_svd_max_rank << std::endl;
            amrex::Print() << "  Tolerance: " << online_svd_tolerance << std::endl;
            amrex::Print() << "  Start step: " << svd_start_step << std::endl;
        }
        
        // Set the SVD start step after reading parameters
        set_potential_svd_start_step(svd_start_step);

        // --- POD parameters (make sure they are read from inputs) ---
        // These control whether snapshot collection and POD prediction are active
        amrex::Print() << "[DEBUG] Reading POD parameters..." << std::endl;
        pp.query("pod_enabled", pod_enabled);
        pp.query("pod_training_steps", pod_training_steps);
        pp.query("pod_sample_interval", pod_sample_interval);
        pp.query("pod_warmup_steps", pod_warmup_steps);
        pp.query("pod_prediction_steps", pod_prediction_steps);
        pp.query("pod_sampling_cycle", pod_sampling_cycle);
        pp.query("pod_prediction_cycle", pod_prediction_cycle);
        pp.query("pod_predict_full_cycle", pod_predict_full_cycle);
        pp.query("pod_num_submodels", pod_num_submodels);
        pp.query("pod_energy_capture_target", pod_energy_capture_target);
        pod_energy_capture_target = std::max(static_cast<Real>(0.90), std::min(static_cast<Real>(0.999999), pod_energy_capture_target));
        pp.query("pod_sigma_rel_cutoff", pod_sigma_rel_cutoff);
        pod_sigma_rel_cutoff = std::max(static_cast<Real>(0.0), std::min(static_cast<Real>(1.0), pod_sigma_rel_cutoff));
        pp.query("pod_max_modes", pod_max_modes);
        pod_max_modes = std::max(1, pod_max_modes);

    // DMD preprocessing / auto-rank options (used by RHS DMD solver)
    pp.query("rhs_dmd_use_control", rhs_dmd_use_control);
    pp.query("rhs_dmd_rank", rhs_dmd_rank);
    pp.query("rhs_dmd_diagonal_scaling", rhs_dmd_diagonal_scaling);
    pp.query("rhs_dmd_auto_rank_energy", rhs_dmd_auto_rank_energy);
    pp.query("rhs_dmd_ridge_lambda", rhs_dmd_ridge_lambda);
    pp.query("rhs_dmd_spectral_radius_cap", rhs_dmd_spectral_radius_cap);
    pp.query("rhs_training_steps", rhs_training_steps);
    pp.query("rhs_prediction_steps", rhs_prediction_steps);
    rhs_dmd_auto_rank_energy = std::max(static_cast<Real>(0.50), std::min(static_cast<Real>(1.0), rhs_dmd_auto_rank_energy));

    // Potential/RHS snapshot collection controls (enable full DMDc workflow)
    bool use_rhs_collection = false;
    pp.query("use_rhs_collection", use_rhs_collection);
    pp.query("rhs_collection_max_rank", rhs_collection_max_rank);
    pp.query("rhs_collection_tolerance", rhs_collection_tolerance);
    pp.query("rhs_collection_start_step", rhs_collection_start_step);

        amrex::Print() << "[DEBUG] POD parameters after query:" << std::endl;
        amrex::Print() << "  pod_enabled: " << pod_enabled << std::endl;
        amrex::Print() << "  pod_training_steps: " << pod_training_steps << std::endl;
        amrex::Print() << "  pod_sample_interval: " << pod_sample_interval << std::endl;
        amrex::Print() << "  pod_warmup_steps: " << pod_warmup_steps << std::endl;
        amrex::Print() << "  pod_prediction_steps: " << pod_prediction_steps << std::endl;
        amrex::Print() << "  pod_sampling_cycle: " << pod_sampling_cycle << std::endl;
        amrex::Print() << "  pod_prediction_cycle: " << pod_prediction_cycle << std::endl;
        amrex::Print() << "  pod_predict_full_cycle: " << pod_predict_full_cycle << std::endl;
        amrex::Print() << "  pod_num_submodels: " << pod_num_submodels << std::endl;
        amrex::Print() << "  pod_energy_capture_target: " << pod_energy_capture_target << std::endl;
        amrex::Print() << "  pod_sigma_rel_cutoff: " << pod_sigma_rel_cutoff << std::endl;
        amrex::Print() << "  pod_max_modes: " << pod_max_modes << std::endl;
    amrex::Print() << "  rhs_dmd_use_control: " << rhs_dmd_use_control << std::endl;
    amrex::Print() << "  rhs_dmd_diagonal_scaling: " << rhs_dmd_diagonal_scaling << std::endl;
    amrex::Print() << "  rhs_dmd_auto_rank_energy: " << rhs_dmd_auto_rank_energy << std::endl;
    amrex::Print() << "  rhs_dmd_ridge_lambda: " << rhs_dmd_ridge_lambda << std::endl;
    amrex::Print() << "  rhs_dmd_rank: " << rhs_dmd_rank << std::endl;
    amrex::Print() << "  rhs_dmd_spectral_radius_cap: " << rhs_dmd_spectral_radius_cap << std::endl;
    amrex::Print() << "  rhs_training_steps: " << rhs_training_steps << std::endl;
    amrex::Print() << "  rhs_prediction_steps: " << rhs_prediction_steps << std::endl;
    amrex::Print() << "  use_rhs_collection: " << use_rhs_collection << std::endl;
    amrex::Print() << "  rhs_collection_max_rank: " << rhs_collection_max_rank << std::endl;
    amrex::Print() << "  rhs_collection_tolerance: " << rhs_collection_tolerance << std::endl;
    amrex::Print() << "  rhs_collection_start_step: " << rhs_collection_start_step << std::endl;

    if (use_rhs_collection) {
        init_rhs_collection(rhs_collection_max_rank, rhs_collection_tolerance);
        amrex::Print() << "  rhs collection enabled; prediction starts after step "
                       << (rhs_collection_start_step + rhs_training_steps) << std::endl;
    }

        if (pod_enabled) {
            amrex::Print() << "POD Training and Prediction enabled:" << std::endl;
            amrex::Print() << "  Training steps: " << pod_training_steps << std::endl;
            amrex::Print() << "  Sample interval: " << pod_sample_interval << std::endl;
            amrex::Print() << "  Warmup steps: " << pod_warmup_steps << std::endl;
            amrex::Print() << "  Prediction steps: " << pod_prediction_steps << std::endl;
        }
    }
}

// utility to copy in data from phi_old and/or phi_new into another multifab
void Vidyut::GetData(
    int lev, Real time, Vector<MultiFab*>& data, Vector<Real>& datatime)
{
    BL_PROFILE("Vidyut::GetData()");
    data.clear();
    datatime.clear();

    const Real teps = (t_new[lev] - t_old[lev]) * 1.e-3;

    if (time > t_new[lev] - teps && time < t_new[lev] + teps)
    {
        data.push_back(&phi_new[lev]);
        datatime.push_back(t_new[lev]);
    } else if (time > t_old[lev] - teps && time < t_old[lev] + teps)
    {
        data.push_back(&phi_old[lev]);
        datatime.push_back(t_old[lev]);
    } else
    {
        data.push_back(&phi_old[lev]);
        data.push_back(&phi_new[lev]);
        datatime.push_back(t_old[lev]);
        datatime.push_back(t_new[lev]);
    }
}

// IB functions
void Vidyut::null_bcoeff_at_ib(
    int ilev,
    Array<MultiFab, AMREX_SPACEDIM>& face_bcoeff,
    MultiFab& Sborder,
    int numcomps)
{
    int captured_ncomps = numcomps;
    for (MFIter mfi(Sborder, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        Array<Box, AMREX_SPACEDIM> face_boxes;
        face_boxes[0] = mfi.nodaltilebox(0);
#if AMREX_SPACEDIM > 1
        face_boxes[1] = mfi.nodaltilebox(1);
#if AMREX_SPACEDIM == 3
        face_boxes[2] = mfi.nodaltilebox(2);
#endif
#endif

        Array4<Real> sb_arr = Sborder.array(mfi);
        GpuArray<Array4<Real>, AMREX_SPACEDIM> face_bcoeff_arr{AMREX_D_DECL(
            face_bcoeff[0].array(mfi), face_bcoeff[1].array(mfi),
            face_bcoeff[2].array(mfi))};

        for (int idim = 0; idim < AMREX_SPACEDIM; idim++)
        {
            amrex::ParallelFor(
                face_boxes[idim],
                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    IntVect face{AMREX_D_DECL(i, j, k)};
                    IntVect lcell{AMREX_D_DECL(i, j, k)};
                    IntVect rcell{AMREX_D_DECL(i, j, k)};

                    lcell[idim] -= 1;
                    int mask_L = int(sb_arr(lcell, CMASK_ID));
                    int mask_R = int(sb_arr(rcell, CMASK_ID));

                    // 1 when both mask_L and mask_R are 0
                    int covered_interface = (!mask_L) * (!mask_R);
                    // 1 when both mask_L and mask_R are 1
                    int regular_interface = (mask_L) * (mask_R);
                    // 1-0 or 0-1 interface
                    int cov_uncov_interface =
                        (mask_L) * (!mask_R) + (!mask_L) * (mask_R);

                    if (cov_uncov_interface) // 1*0 0*1 cases
                    {
                        for (int sp = 0; sp < captured_ncomps; sp++)
                        {
                            face_bcoeff_arr[idim](face, sp) = 0.0;
                        }
                    } else if (covered_interface) // 0*0 case
                    {
                        // keeping bcoeff non zero in dead cells just in case
                        for (int sp = 0; sp < captured_ncomps; sp++)
                        {
                            face_bcoeff_arr[idim](face, sp) = 1.0;
                        }
                    } else
                    {
                        // do nothing
                    }
                });
        }
    }
}

void Vidyut::set_explicit_fluxes_at_ib(
    int ilev,
    MultiFab& rhs,
    MultiFab& acoeff,
    MultiFab& Sborder,
    Real time,
    int compid,
    int rhscompid)
{
    Real captured_gastemp = gas_temperature;
    Real captured_gaspres = gas_pressure;
    Real captured_time = time;
    int solved_comp = compid;
    int rhs_comp = rhscompid;
    ProbParm const* localprobparm = d_prob_parm;

    for (MFIter mfi(Sborder, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto dx = geom[ilev].CellSizeArray();
        auto prob_lo = geom[ilev].ProbLoArray();
        auto prob_hi = geom[ilev].ProbHiArray();
        const Box& domain = geom[ilev].Domain();
        const int* domlo_arr = geom[ilev].Domain().loVect();
        const int* domhi_arr = geom[ilev].Domain().hiVect();

        GpuArray<int, AMREX_SPACEDIM> domlo = {
            AMREX_D_DECL(domlo_arr[0], domlo_arr[1], domlo_arr[2])};
        GpuArray<int, AMREX_SPACEDIM> domhi = {
            AMREX_D_DECL(domhi_arr[0], domhi_arr[1], domhi_arr[2])};

        Array4<Real> sb_arr = Sborder.array(mfi);
        Array4<Real> rhs_arr = rhs.array(mfi);
        Array4<Real> acoeff_arr = acoeff.array(mfi);

        Array<Box, AMREX_SPACEDIM> face_boxes;
        face_boxes[0] = mfi.nodaltilebox(0);
#if AMREX_SPACEDIM > 1
        face_boxes[1] = mfi.nodaltilebox(1);
#if AMREX_SPACEDIM == 3
        face_boxes[2] = mfi.nodaltilebox(2);
#endif
#endif
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            if (sb_arr(i, j, k, CMASK_ID) == 0.0)
            {
                rhs_arr(i, j, k, rhscompid) = 0.0;
            }
        });

        for (int idim = 0; idim < AMREX_SPACEDIM; idim++)
        {

            amrex::ParallelFor(
                face_boxes[idim], [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    IntVect face{AMREX_D_DECL(i, j, k)};
                    IntVect lcell{AMREX_D_DECL(i, j, k)};
                    IntVect rcell{AMREX_D_DECL(i, j, k)};
                    lcell[idim] -= 1;

                    int mask_L = int(sb_arr(lcell, CMASK_ID));
                    int mask_R = int(sb_arr(rcell, CMASK_ID));

                    int cov_uncov_interface =
                        (mask_L) * (!mask_R) + (!mask_L) * (mask_R);

                    if (cov_uncov_interface) // 1-0 or 0-1 interface
                    {
                        int sgn = (int(sb_arr(lcell, CMASK_ID)) == 1) ? 1 : -1;
                        IntVect intcell = (sgn == 1) ? lcell : rcell;

                        user_transport::bc_ib(
                            face, idim, sgn, solved_comp, rhs_comp, sb_arr,
                            acoeff_arr, rhs_arr, domlo, domhi, prob_lo, prob_hi,
                            dx, captured_time, *localprobparm, captured_gastemp,
                            captured_gaspres);
                    }
                });
        }
    }
}

void Vidyut::set_solver_mask(
    Vector<iMultiFab>& solvermask, Vector<MultiFab>& Sborder)
{
    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        for (MFIter mfi(Sborder[ilev], TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Array4<Real> sb_arr = Sborder[ilev].array(mfi);
            Array4<int> smask_arr = solvermask[ilev].array(mfi);
            const Box& bx = mfi.tilebox();

            amrex::ParallelFor(
                bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    smask_arr(i, j, k) = int(sb_arr(i, j, k, CMASK_ID));
                });
        }
    }
}

void Vidyut::correct_efields_ib(
    Vector<MultiFab>& Sborder,
    Vector<Array<MultiFab, AMREX_SPACEDIM>>& efield_fc,
    Real time)
{
    Real captured_time = time;
    ProbParm const* localprobparm = d_prob_parm;
    Real captured_gastemp = gas_temperature;
    Real captured_gaspres = gas_pressure;

    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        for (MFIter mfi(Sborder[ilev], TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Array4<Real> sb_arr = Sborder[ilev].array(mfi);
            const Box& bx = mfi.tilebox();
            const auto dx = geom[ilev].CellSizeArray();
            auto prob_lo = geom[ilev].ProbLoArray();
            auto prob_hi = geom[ilev].ProbHiArray();
            const Box& domain = geom[ilev].Domain();
            const int* domlo_arr = geom[ilev].Domain().loVect();
            const int* domhi_arr = geom[ilev].Domain().hiVect();

            GpuArray<int, AMREX_SPACEDIM> domlo = {
                AMREX_D_DECL(domlo_arr[0], domlo_arr[1], domlo_arr[2])};
            GpuArray<int, AMREX_SPACEDIM> domhi = {
                AMREX_D_DECL(domhi_arr[0], domhi_arr[1], domhi_arr[2])};

            Array<Box, AMREX_SPACEDIM> face_boxes;
            face_boxes[0] = mfi.nodaltilebox(0);
#if AMREX_SPACEDIM > 1
            face_boxes[1] = mfi.nodaltilebox(1);
#if AMREX_SPACEDIM == 3
            face_boxes[2] = mfi.nodaltilebox(2);
#endif
#endif
            GpuArray<Array4<Real>, AMREX_SPACEDIM> efield_fc_arr{AMREX_D_DECL(
                efield_fc[ilev][0].array(mfi), efield_fc[ilev][1].array(mfi),
                efield_fc[ilev][2].array(mfi))};

            for (int idim = 0; idim < AMREX_SPACEDIM; idim++)
            {
                amrex::ParallelFor(
                    face_boxes[idim],
                    [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                        IntVect face{AMREX_D_DECL(i, j, k)};
                        IntVect lcell{AMREX_D_DECL(i, j, k)};
                        IntVect rcell{AMREX_D_DECL(i, j, k)};
                        lcell[idim] -= 1;

                        int mask_L = int(sb_arr(lcell, CMASK_ID));
                        int mask_R = int(sb_arr(rcell, CMASK_ID));

                        // 1 when both mask_L and mask_R are 0
                        int covered_interface = (!mask_L) * (!mask_R);

                        // 1-0 or 0-1 interface
                        int cov_uncov_interface =
                            (mask_L) * (!mask_R) + (!mask_L) * (mask_R);

                        if (covered_interface)
                        {
                            efield_fc_arr[idim](face) = 0.0;
                        } else if (cov_uncov_interface)
                        {
                            // FIXME/WARNING: this logic will work if there
                            // sufficient number of valid cells between two
                            // immersed boundaries. situation like
                            // covered|valid|covered will cause problems

                            int sgn = (mask_L == 1) ? 1 : -1;
                            amrex::Real pot_grad = get_onesided_grad(
                                face, sgn, idim, POT_ID, dx, sb_arr);
                            efield_fc_arr[idim](face) = -pot_grad;
                        } else
                        {
                            // do nothing
                        }
                    });
            }
        }
    }

    for (int ilev = 0; ilev <= finest_level; ilev++)
    {
        const Array<const MultiFab*, AMREX_SPACEDIM> allefieldcomps = {
            AMREX_D_DECL(
                &efield_fc[ilev][0], &efield_fc[ilev][1], &efield_fc[ilev][2])};

        average_face_to_cellcenter(phi_new[ilev], EFX_ID, allefieldcomps);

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
                    s_arr(i, j, k, E_ID); // Only use heavy species densities

                for (int dim = 0; dim < AMREX_SPACEDIM; dim++)
                    Esum += Evect[dim] * Evect[dim];
                s_arr(i, j, k, REF_ID) = (pow(Esum, 0.5) / ndens) / 1.0e-21;
            });
    }
}

#ifdef ENABLE_IB_FIELD_INTERPOLATION
void Vidyut::interpolate_fields_ib(
    Vector<MultiFab>& Sborder, int startcomp, int numcomp)
{
    for (int lev = 0; lev <= finest_level; lev++)
    {
        const auto& sb_arrays = Sborder[lev].arrays();
        const auto prob_lo = geom[lev].ProbLoArray();
        const auto prob_hi = geom[lev].ProbHiArray();
        const int* domlo_arr = geom[lev].Domain().loVect();
        const int* domhi_arr = geom[lev].Domain().hiVect();
        const GpuArray<int, AMREX_SPACEDIM> domlo = {
            AMREX_D_DECL(domlo_arr[0], domlo_arr[1], domlo_arr[2])};
        const GpuArray<int, AMREX_SPACEDIM> domhi = {
            AMREX_D_DECL(domhi_arr[0], domhi_arr[1], domhi_arr[2])};
        const auto dx = geom[lev].CellSizeArray();
        ProbParm const* localprobparm = d_prob_parm;

        amrex::ParallelFor(
            Sborder[lev], Sborder[lev].nGrowVect(), numcomp,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) noexcept {
                auto& statefab = sb_arrays[nbx];
                const IntVect iv{AMREX_D_DECL(i, j, k)};
                if ((n != CMASK_ID))
                {
                    if ((statefab(iv, CMASK_ID) < (1 - 1e-16)) &&
                        (statefab(iv, CMASK_ID) > 1e-16))
                    {
                        amrex::Real xib[AMREX_SPACEDIM];
                        user_transport::get_surface_point(
                            iv, prob_lo, prob_hi, domlo, domhi, dx,
                            *localprobparm, xib);

                        const amrex::Real xi =
                            (xib[0] - (prob_lo[0] + iv[0] * dx[0])) / dx[0];
                        const amrex::Real yi =
                            (xib[1] - (prob_lo[1] + iv[1] * dx[1])) / dx[1];
#if (AMREX_SPACEDIM == 3)
                        const amrex::Real zi =
                            (xib[2] - (prob_lo[2] + iv[2] * dx[2])) / dx[2];
#endif

                        amrex::Real interp_val = 0.0;
                        amrex::Real weight_sum = 0.0;

#if (AMREX_SPACEDIM == 3)
                        for (int kk = -1; kk <= 1; kk++)
                        {
#endif
                            for (int jj = -1; jj <= 1; jj++)
                            {
                                for (int ii = -1; ii <= 1; ii++)
                                {
                                    const IntVect ivn =
                                        iv + IntVect(AMREX_D_DECL(ii, jj, kk));
                                    if (((ivn[0] >= domlo[0]) &&
                                         (ivn[0] <= domhi[0])) &&
                                        ((ivn[1] >= domlo[1]) &&
                                         (ivn[1] <= domhi[1])) &&
#if (AMREX_SPACEDIM == 3)
                                        ((ivn[2] >= domlo[2]) &&
                                         (ivn[2] <= domhi[2])) &&
#endif
                                        (statefab(ivn, CMASK_ID) >=
                                         (1 - 1e-16)))
                                    {
                                        const amrex::Real dx = xi - (ii + 0.5);
                                        const amrex::Real dy = yi - (jj + 0.5);
                                        const amrex::Real dz =
                                            AMREX_D_PICK(0, 0, zi - (kk + 0.5));
                                        const amrex::Real dist =
                                            sqrt(dx * dx + dy * dy + dz * dz);

                                        if (dist > 1e-16)
                                        {
                                            const amrex::Real weight =
                                                1.0 / dist;
                                            interp_val +=
                                                weight *
                                                statefab(ivn, startcomp + n);
                                            weight_sum += weight;
                                        }
                                    }
                                }
                            }
#if (AMREX_SPACEDIM == 3)
                        }
#endif

                        if (weight_sum > 1e-16)
                        {
                            statefab(i, j, k, startcomp + n) =
                                interp_val / weight_sum;
                        }
                    }
                }
            });
    }
}
#endif

void Vidyut::null_field_in_covered_cells(
    Vector<MultiFab>& fld,
    Vector<MultiFab>& Sborder,
    int startcomp,
    int numcomp)
{

    // multiply syntax
    // Multiply (FabArray<FAB>& dst, FabArray<FAB> const& src,
    // int srccomp, int dstcomp, int numcomp, int nghost)

    for (int lev = 0; lev <= finest_level; lev++)
    {
        for (int c = startcomp; c < (startcomp + numcomp); c++)
        {
            amrex::MultiFab::Multiply(
                fld[lev], Sborder[lev], CMASK_ID, c, 1, 0);
        }
    }
}

// ========================================
// Potential SVD Analysis Implementation
// ========================================

void Vidyut::init_potential_svd_analysis(int max_rank, Real tolerance)
{
    potential_svd_analysis_enabled = true;
    potential_svd_max_rank = max_rank;
    potential_svd_tolerance = tolerance;
    potential_svd_current_rank = 0;
    
    // Initialize potential history storage
    potential_history.resize(num_potential_time_levels);
    potential_time_history.resize(num_potential_time_levels, -1.0);
    current_potential_index = 0;
    
    // Initialize potential history MultiFabs
    for (int t = 0; t < num_potential_time_levels; ++t) {
        potential_history[t].resize(finest_level + 1);
        for (int lev = 0; lev <= finest_level; ++lev) {
            const BoxArray& ba = grids[lev];
            const DistributionMapping& dm = dmap[lev];
            potential_history[t][lev].define(ba, dm, 1, 0);
            potential_history[t][lev].setVal(0.0);
        }
    }
    
    // Clear previous SVD data
    potential_svd_U.clear();
    potential_svd_sigma.clear();
    potential_svd_V.clear();
    svd_mean_potential.clear();
    
    amrex::Print() << "\n=== Initialized Potential SVD Analysis ===" << std::endl;
    amrex::Print() << "Max rank: " << potential_svd_max_rank << std::endl;
    amrex::Print() << "Tolerance: " << potential_svd_tolerance << std::endl;
    amrex::Print() << "Time levels: " << num_potential_time_levels << std::endl;
    amrex::Print() << "=========================================\n" << std::endl;
}

void Vidyut::set_potential_svd_start_step(int start_step)
{
    potential_svd_start_step = start_step;
    amrex::Print() << "SVD start step set to: " << potential_svd_start_step << std::endl;
}

void Vidyut::store_potential_at_time(const Vector<MultiFab>& potential, Real time)
{
    if (!potential_svd_analysis_enabled) return;
    
    // Debug output
    amrex::Print() << "DEBUG: store_potential_at_time called at step " << istep[0] 
                   << ", time " << time << ", plot_int=" << plot_int 
                   << ", svd_start_step=" << potential_svd_start_step << std::endl;
    
    // Check if we've reached the start step
    if (istep[0] < potential_svd_start_step) {
        amrex::Print() << "DEBUG: Skipping storage before start step (step " << istep[0] 
                       << " < " << potential_svd_start_step << ")" << std::endl;
        return;
    }
    
    // Only store data according to plot_int intervals (starting from start_step)
    int steps_since_start = istep[0] - potential_svd_start_step;
    if (plot_int > 0 && (steps_since_start % plot_int != 0)) {
        amrex::Print() << "DEBUG: Skipping storage (steps since start " << steps_since_start 
                       << " % " << plot_int << " = " << (steps_since_start % plot_int) << ")" << std::endl;
        return; // Skip storing if not at plot_int interval
    }
    
    // Check if we need to expand storage capacity
    if (current_potential_index >= num_potential_time_levels) {
        amrex::Print() << "Expanding potential storage capacity from " << num_potential_time_levels 
                       << " to " << (num_potential_time_levels + 100) << " time levels" << std::endl;
        
        // Expand storage arrays
        num_potential_time_levels += 100;
        potential_history.resize(num_potential_time_levels);
        potential_time_history.resize(num_potential_time_levels, -1.0);
        
        // Initialize new MultiFab entries
        for (int t = current_potential_index; t < num_potential_time_levels; ++t) {
            potential_history[t].resize(finest_level + 1);
            for (int lev = 0; lev <= finest_level; ++lev) {
                const BoxArray& ba = grids[lev];
                const DistributionMapping& dm = dmap[lev];
                potential_history[t][lev].define(ba, dm, 1, 0);
                potential_history[t][lev].setVal(0.0);
            }
        }
    }
    
    // Store potential data at current index (sequential storage)
    for (int lev = 0; lev <= finest_level && lev < potential.size(); ++lev) {
        MultiFab::Copy(potential_history[current_potential_index][lev], potential[lev], 0, 0, 1, 0);
    }
    potential_time_history[current_potential_index] = time;
    
    amrex::Print() << "Stored potential at time " << time 
                   << " (index " << current_potential_index << "/" << num_potential_time_levels << ")" << std::endl;
    
    ++current_potential_index;
}

void Vidyut::update_potential_svd_analysis()
{
    if (!potential_svd_analysis_enabled) return;
    
    amrex::Print() << "\n=== Updating Potential SVD Analysis ===" << std::endl;
    
    // Collect all stored potential data
    Vector<Vector<Real>> potential_data_matrix; // [time_step][spatial_index]
    Vector<Real> valid_times;
    
    // Determine total number of spatial points (AMR level 0 only)
    int total_spatial_points = 0;
    if (finest_level >= 0 && current_potential_index > 0) {
        const MultiFab& potential_sample = potential_history[0][0];
        for (MFIter mfi(potential_sample); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            total_spatial_points += bx.numPts();
        }
    }
    
    amrex::Print() << "Total spatial points: " << total_spatial_points << std::endl;
    
    // Collect potential data chronologically
    for (int t = 0; t < current_potential_index; ++t) {
        if (potential_time_history[t] >= 0.0) {
            Vector<Real> spatial_data;
            spatial_data.reserve(total_spatial_points);
            
            const MultiFab& potential_mf = potential_history[t][0];
            for (MFIter mfi(potential_mf); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.validbox();
                const Array4<const Real>& potential_arr = potential_mf.const_array(mfi);
                
                amrex::Loop(bx, [&](int i, int j, int k) {
                    spatial_data.push_back(potential_arr(i,j,k,0));  // Now 0 is correct since we store single-component potential
                });
            }
            
            potential_data_matrix.push_back(spatial_data);
            valid_times.push_back(potential_time_history[t]);
            
            amrex::Print() << "Collected potential data at time " << potential_time_history[t] 
                           << " (spatial points: " << spatial_data.size() << ")" << std::endl;
        }
    }
    
    int num_time_steps = potential_data_matrix.size();
    if (num_time_steps == 0) {
        amrex::Print() << "No potential data available for SVD analysis" << std::endl;
        return;
    }
    
    amrex::Print() << "Performing SVD on matrix of size " << total_spatial_points 
                   << " x " << num_time_steps << std::endl;
    
    // Transpose data matrix to be spatial_points x time_steps
    Vector<Vector<Real>> transposed_matrix(total_spatial_points);
    for (int i = 0; i < total_spatial_points; ++i) {
        transposed_matrix[i].resize(num_time_steps);
        for (int t = 0; t < num_time_steps; ++t) {
            transposed_matrix[i][t] = potential_data_matrix[t][i];
        }
    }

    // Initialize mean potential storage with zeros (no centering applied)
    svd_mean_potential.clear();
    svd_mean_potential.resize(total_spatial_points, 0.0);

    amrex::Print() << "SVD analysis: Using raw data without centering/averaging" << std::endl;    // Perform SVD using incremental SVD method
    IncrementalSVD svd_solver(potential_svd_max_rank, potential_svd_tolerance);
    
    // Initialize with first time step
    if (num_time_steps > 0) {
        // Convert first time step to MultiFab format
        MultiFab first_step_mf;
        first_step_mf.define(potential_history[0][0].boxArray(), 
                            potential_history[0][0].DistributionMap(), 1, 0);
        
        // Copy first time step data
        int spatial_idx = 0;
        for (MFIter mfi(first_step_mf); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            const Array4<Real>& mf_arr = first_step_mf.array(mfi);
            
            amrex::Loop(bx, [&](int i, int j, int k) {
                if (spatial_idx < transposed_matrix.size()) {
                    mf_arr(i,j,k,0) = transposed_matrix[spatial_idx][0];
                    spatial_idx++;
                }
            });
        }
        
        svd_solver.initialize(first_step_mf);
        
        // Add remaining time steps
        for (int t = 1; t < num_time_steps; ++t) {
            MultiFab time_step_mf;
            time_step_mf.define(potential_history[0][0].boxArray(), 
                               potential_history[0][0].DistributionMap(), 1, 0);
            
            spatial_idx = 0;
            for (MFIter mfi(time_step_mf); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.validbox();
                const Array4<Real>& mf_arr = time_step_mf.array(mfi);
                
                amrex::Loop(bx, [&](int i, int j, int k) {
                    if (spatial_idx < transposed_matrix.size()) {
                        mf_arr(i,j,k,0) = transposed_matrix[spatial_idx][t];
                        spatial_idx++;
                    }
                });
            }
            
            svd_solver.addData(time_step_mf);
        }
    }
    
    // Extract SVD components
    potential_svd_sigma = svd_solver.getSingularValues();
    potential_svd_current_rank = svd_solver.getRank();
    
    // Convert MultiFab U to Vector<Vector<Real>>
    const Vector<MultiFab>& U_multifab = svd_solver.getU();
    potential_svd_U.clear();
    potential_svd_U.resize(potential_svd_current_rank);
    
    for (int mode = 0; mode < potential_svd_current_rank; ++mode) {
        potential_svd_U[mode].resize(total_spatial_points);
        int spatial_idx = 0;
        
        for (MFIter mfi(U_multifab[mode]); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            const Array4<const Real>& u_arr = U_multifab[mode].const_array(mfi);
            
            amrex::Loop(bx, [&](int i, int j, int k) {
                if (spatial_idx < potential_svd_U[mode].size()) {
                    potential_svd_U[mode][spatial_idx++] = u_arr(i,j,k,0);
                }
            });
        }
    }
    
    // Get V matrix (temporal coefficients)
    potential_svd_V = svd_solver.getV();
    
    // Validation: Check SVD reconstruction quality
    amrex::Print() << "\n=== SVD Quality Validation ===" << std::endl;
    
    // Compute total data energy
    Real total_data_energy = 0.0;
    for (int i = 0; i < total_spatial_points; ++i) {
        for (int t = 0; t < num_time_steps; ++t) {
            total_data_energy += transposed_matrix[i][t] * transposed_matrix[i][t];
        }
    }
    
    // Compute SVD energy
    Real svd_energy = 0.0;
    for (int i = 0; i < potential_svd_current_rank; ++i) {
        svd_energy += potential_svd_sigma[i] * potential_svd_sigma[i];
    }
    
    Real energy_ratio = (total_data_energy > 0) ? svd_energy / total_data_energy : 0.0;
    
    amrex::Print() << "Total data energy: " << total_data_energy << std::endl;
    amrex::Print() << "SVD captured energy: " << svd_energy << std::endl;
    amrex::Print() << "Energy capture ratio: " << energy_ratio * 100.0 << "%" << std::endl;
    
    if (energy_ratio < 0.9) {
        amrex::Print() << "WARNING: SVD captured less than 90% of data energy!" << std::endl;
    }
    
    // Display singular values with energy fractions
    amrex::Print() << "\n=== Singular Values and Energy Analysis ===" << std::endl;
    Real cumulative_energy = 0.0;
    for (int i = 0; i < potential_svd_current_rank; ++i) {
        Real mode_energy = potential_svd_sigma[i] * potential_svd_sigma[i];
        cumulative_energy += mode_energy;
        Real energy_fraction = (svd_energy > 0) ? mode_energy / svd_energy : 0.0;
        Real cumulative_fraction = (svd_energy > 0) ? cumulative_energy / svd_energy : 0.0;
        
        amrex::Print() << "Mode " << std::setw(3) << i 
                       << ": σ=" << std::scientific << std::setprecision(6) << potential_svd_sigma[i]
                       << ", energy=" << mode_energy
                       << " (" << std::fixed << std::setprecision(2) << energy_fraction * 100.0 << "%"
                       << ", cumulative=" << cumulative_fraction * 100.0 << "%)" << std::endl;
    }
    
    amrex::Print() << "SVD analysis complete. Current rank: " << potential_svd_current_rank << std::endl;
    
    // Create centered data matrix for export
    Vector<Vector<Real>> centered_matrix = transposed_matrix;
    
    // Calculate mean for each spatial point
    Vector<Real> spatial_means(total_spatial_points, 0.0);
    for (int i = 0; i < total_spatial_points; ++i) {
        Real sum = 0.0;
        for (int t = 0; t < num_time_steps; ++t) {
            sum += centered_matrix[i][t];
        }
        spatial_means[i] = sum / num_time_steps;
    }
    
    // Center the data
    for (int i = 0; i < total_spatial_points; ++i) {
        for (int t = 0; t < num_time_steps; ++t) {
            centered_matrix[i][t] -= spatial_means[i];
        }
    }
    
    amrex::Print() << "Created centered data matrix for export (mean-subtracted)" << std::endl;
    amrex::Print() << "Mean value range: [" << *std::min_element(spatial_means.begin(), spatial_means.end())
                   << ", " << *std::max_element(spatial_means.begin(), spatial_means.end()) << "]" << std::endl;
    
    // Export ORIGINAL PHYSICAL DATA matrices for Python analysis (not centered!)
    export_svd_data_to_files(transposed_matrix, valid_times);
    
    amrex::Print() << "==============================\n" << std::endl;
}

void Vidyut::analyze_potential_modes(int max_modes_to_show) const
{
    if (!potential_svd_analysis_enabled || potential_svd_current_rank == 0) {
        amrex::Print() << "Potential SVD analysis not available" << std::endl;
        return;
    }
    
    amrex::Print() << "\n=== Complete Potential SVD Analysis ===" << std::endl;
    amrex::Print() << "Total number of modes: " << potential_svd_current_rank << std::endl;
    
    // Display all singular values with scientific notation
    amrex::Print() << "\n=== All Singular Values ===" << std::endl;
    for (int i = 0; i < potential_svd_current_rank; ++i) {
        amrex::Print() << std::scientific << std::setprecision(6) 
                       << "σ[" << std::setw(2) << i << "] = " 
                       << potential_svd_sigma[i] << std::endl;
    }
    
    // Calculate total energy
    Real total_energy = 0.0;
    for (int i = 0; i < potential_svd_current_rank; ++i) {
        total_energy += potential_svd_sigma[i] * potential_svd_sigma[i];
    }
    
    amrex::Print() << "\n=== Detailed Potential Mode Analysis ===" << std::endl;
    amrex::Print() << "Analyzing top " << max_modes_to_show << " modes" << std::endl;
    
    Real cumulative_energy = 0.0;
    int modes_to_analyze = std::min(max_modes_to_show, potential_svd_current_rank);
    
    for (int i = 0; i < modes_to_analyze; ++i) {
        Real mode_energy = potential_svd_sigma[i] * potential_svd_sigma[i];
        Real energy_fraction = (total_energy > 0) ? mode_energy / total_energy : 0.0;
        cumulative_energy += energy_fraction;
        
        amrex::Print() << "Mode " << i << ":" << std::endl;
        amrex::Print() << "  Singular value: " << potential_svd_sigma[i] << std::endl;
        amrex::Print() << "  Energy fraction: " << energy_fraction * 100 << "%" << std::endl;
        amrex::Print() << "  Cumulative energy: " << cumulative_energy * 100 << "%" << std::endl;
        
        // Analyze temporal coefficients (V matrix)
        if (i < potential_svd_V.size()) {
            const Vector<Real>& temporal_coeffs = potential_svd_V[i];
            Real min_coeff = *std::min_element(temporal_coeffs.begin(), temporal_coeffs.end());
            Real max_coeff = *std::max_element(temporal_coeffs.begin(), temporal_coeffs.end());
            Real mean_coeff = std::accumulate(temporal_coeffs.begin(), temporal_coeffs.end(), 0.0) / temporal_coeffs.size();
            
            amrex::Print() << "  Temporal coefficients: min=" << min_coeff 
                           << ", max=" << max_coeff << ", mean=" << mean_coeff << std::endl;
        }
        
        // Analyze spatial mode (U matrix)
        if (i < potential_svd_U.size()) {
            const Vector<Real>& spatial_mode = potential_svd_U[i];
            Real min_mode = *std::min_element(spatial_mode.begin(), spatial_mode.end());
            Real max_mode = *std::max_element(spatial_mode.begin(), spatial_mode.end());
            
            // Compute norm of spatial mode
            Real mode_norm = 0.0;
            for (Real val : spatial_mode) {
                mode_norm += val * val;
            }
            mode_norm = std::sqrt(mode_norm);
            
            amrex::Print() << "  Spatial mode: min=" << min_mode << ", max=" << max_mode 
                           << ", norm=" << mode_norm << std::endl;
        }
    }
    
    // Calculate compression ratio
    int original_storage = svd_mean_potential.size() * current_potential_index;
    int compressed_storage = svd_mean_potential.size() + 
                           potential_svd_current_rank * (svd_mean_potential.size() + current_potential_index);
    Real compression_ratio = (original_storage > 0) ? 
        static_cast<Real>(compressed_storage) / original_storage : 0.0;
    
    amrex::Print() << "Storage compression ratio with " << potential_svd_current_rank 
                   << " modes: " << compression_ratio << std::endl;
    amrex::Print() << "========================\n" << std::endl;
}

void Vidyut::reconstruct_potential_from_svd(Vector<MultiFab>& reconstructed_potential, int num_modes) const
{
    if (!potential_svd_analysis_enabled || potential_svd_current_rank == 0) {
        amrex::Print() << "Potential SVD analysis not available for reconstruction" << std::endl;
        return;
    }
    
    amrex::Print() << "\n=== Reconstructing Potential from SVD ===" << std::endl;
    
    int modes_to_use = (num_modes < 0) ? potential_svd_current_rank : std::min(num_modes, potential_svd_current_rank);
    amrex::Print() << "Using " << modes_to_use << " modes for reconstruction" << std::endl;
    
    // Get the most recent time step for reconstruction
    int most_recent_time = current_potential_index - 1;
    if (most_recent_time < 0 || most_recent_time >= potential_svd_V[0].size()) {
        amrex::Print() << "Invalid time index for reconstruction: " << most_recent_time << std::endl;
        return;
    }
    
    // Reconstruct spatial field (no mean field added - using raw data)
    Vector<Real> reconstructed_spatial(svd_mean_potential.size(), 0.0);
    
    // Add contribution from selected modes (no mean field)
    for (int mode = 0; mode < modes_to_use; ++mode) {
        Real temporal_coeff = potential_svd_V[mode][most_recent_time];
        for (int i = 0; i < svd_mean_potential.size(); ++i) {
            reconstructed_spatial[i] += potential_svd_sigma[mode] * potential_svd_U[mode][i] * temporal_coeff;
        }
    }
    
    // Copy reconstructed data to MultiFab
    reconstructed_potential.resize(finest_level + 1);
    for (int lev = 0; lev <= finest_level; ++lev) {
        const BoxArray& ba = grids[lev];
        const DistributionMapping& dm = dmap[lev];
        reconstructed_potential[lev].define(ba, dm, 1, 0);
    }
    
    // Fill level 0 with reconstructed data
    int spatial_idx = 0;
    MultiFab& potential_mf = reconstructed_potential[0];
    for (MFIter mfi(potential_mf); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const Array4<Real>& potential_arr = potential_mf.array(mfi);
        
        amrex::Loop(bx, [&](int i, int j, int k) {
            if (spatial_idx < reconstructed_spatial.size()) {
                potential_arr(i,j,k,0) = reconstructed_spatial[spatial_idx++];
            }
        });
    }
    
    // Compute reconstruction error
    Real reconstruction_error = 0.0;
    Real original_norm = 0.0;
    
    // Compare with most recent potential in history
    int most_recent_idx = current_potential_index - 1;
    if (most_recent_idx >= 0 && potential_time_history[most_recent_idx] >= 0.0) {
        const MultiFab& original_potential = potential_history[most_recent_idx][0];
        
        for (MFIter mfi(original_potential); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            const Array4<const Real>& orig_arr = original_potential.const_array(mfi);
            const Array4<const Real>& recon_arr = reconstructed_potential[0].const_array(mfi);
            
            amrex::Loop(bx, [&](int i, int j, int k) {
                Real diff = orig_arr(i,j,k,0) - recon_arr(i,j,k,0);
                reconstruction_error += diff * diff;
                original_norm += orig_arr(i,j,k,0) * orig_arr(i,j,k,0);
            });
        }
    }
    
    Real relative_error = (original_norm > 0) ? 
        std::sqrt(reconstruction_error / original_norm) : 0.0;
    
    amrex::Print() << "Potential reconstruction complete." << std::endl;
    amrex::Print() << "Relative reconstruction error: " << relative_error << std::endl;
    amrex::Print() << "===============================\n" << std::endl;
}

void Vidyut::export_svd_data_to_files(const Vector<Vector<Real>>& data_matrix, const Vector<Real>& times) const
{
    if (!potential_svd_analysis_enabled || data_matrix.empty()) {
        amrex::Print() << "No SVD data to export" << std::endl;
        return;
    }
    
    amrex::Print() << "\n=== Exporting SVD Data for Python Analysis ===" << std::endl;
    
    // Export potential data matrix (spatial_points x time_steps) - export the PURE POTENTIAL DATA
    {
        std::ofstream data_file("potential_data_matrix.txt");
        if (data_file.is_open()) {
            // Header: dimensions
            data_file << "# Potential data matrix (PURE POTENTIAL DATA): " << data_matrix.size() << " spatial points x " << data_matrix[0].size() << " time steps\n";
            data_file << "# Format: each row is one spatial point across all time steps\n";
            data_file << "# This is the PURE POTENTIAL DATA in Volts (extracted before species transport contamination)\n";
            
            for (size_t i = 0; i < data_matrix.size(); ++i) {
                for (size_t t = 0; t < data_matrix[i].size(); ++t) {
                    if (t > 0) data_file << " ";
                    data_file << std::scientific << std::setprecision(12) << data_matrix[i][t];
                }
                data_file << "\n";
            }
            data_file.close();
            amrex::Print() << "Exported RAW PHYSICAL potential data matrix to potential_data_matrix.txt" << std::endl;
        }
    }
    
    // Export time vector
    {
        std::ofstream time_file("time_vector.txt");
        if (time_file.is_open()) {
            time_file << "# Time vector for " << times.size() << " time steps\n";
            for (size_t t = 0; t < times.size(); ++t) {
                time_file << std::scientific << std::setprecision(12) << times[t] << "\n";
            }
            time_file.close();
            amrex::Print() << "Exported time vector to time_vector.txt" << std::endl;
        }
    }
    
    // Export SVD results
    {
        std::ofstream svd_file("svd_results.txt");
        if (svd_file.is_open()) {
            svd_file << "# SVD Results\n";
            svd_file << "# Rank: " << potential_svd_current_rank << "\n";
            svd_file << "# Singular values (sigma)\n";
            for (int i = 0; i < potential_svd_current_rank; ++i) {
                svd_file << std::scientific << std::setprecision(12) << potential_svd_sigma[i] << "\n";
            }
            svd_file.close();
            amrex::Print() << "Exported SVD singular values to svd_results.txt" << std::endl;
        }
    }
    
    // Export spatial modes (U matrix) - each column is a mode
    {
        std::ofstream u_file("spatial_modes.txt");
        if (u_file.is_open()) {
            u_file << "# Spatial modes (U matrix): " << data_matrix.size() << " spatial points x " << potential_svd_U.size() << " modes\n";
            u_file << "# Format: each row is one spatial point across all modes, each column is one mode\n";
            
            for (size_t i = 0; i < data_matrix.size(); ++i) {  // Loop over spatial points
                for (size_t mode = 0; mode < potential_svd_U.size(); ++mode) {  // Loop over modes
                    if (mode > 0) u_file << " ";
                    u_file << std::scientific << std::setprecision(12) << potential_svd_U[mode][i];
                }
                u_file << "\n";
            }
            u_file.close();
            amrex::Print() << "Exported spatial modes to spatial_modes.txt" << std::endl;
        }
    }
    
    // Export temporal coefficients (V matrix)
    {
        std::ofstream v_file("temporal_coefficients.txt");
        if (v_file.is_open()) {
            v_file << "# Temporal coefficients (V matrix): " << times.size() << " time steps x " << potential_svd_V.size() << " modes\n";
            v_file << "# Format: each row is one time step across all modes\n";
            
            for (size_t t = 0; t < times.size() && t < potential_svd_V.size(); ++t) {
                for (size_t mode = 0; mode < potential_svd_V[t].size(); ++mode) {
                    if (mode > 0) v_file << " ";
                    v_file << std::scientific << std::setprecision(12) << potential_svd_V[t][mode];
                }
                v_file << "\n";
            }
            v_file.close();
            amrex::Print() << "Exported temporal coefficients to temporal_coefficients.txt" << std::endl;
        }
    }
    
    // Export mean potential field (all zeros - no centering applied)
    {
        std::ofstream mean_file("mean_potential.txt");
        if (mean_file.is_open()) {
            mean_file << "# Mean potential field (no centering applied): " << svd_mean_potential.size() << " spatial points\n";
            mean_file << "# All values are zero as no averaging/centering was performed\n";
            for (size_t i = 0; i < svd_mean_potential.size(); ++i) {
                mean_file << std::scientific << std::setprecision(12) << svd_mean_potential[i] << "\n";
            }
            mean_file.close();
            amrex::Print() << "Exported mean potential field to mean_potential.txt (all zeros - no centering)" << std::endl;
        }
    }
    
    amrex::Print() << "SVD data export complete!" << std::endl;
    amrex::Print() << "Files created: potential_data_matrix.txt, time_vector.txt, svd_results.txt," << std::endl;
    amrex::Print() << "               spatial_modes.txt, temporal_coefficients.txt, mean_potential.txt" << std::endl;
}

// Online incremental SVD functions

void Vidyut::init_online_incremental_svd()
{
    if (!use_online_incremental_svd) {
        return;
    }
    
    amrex::Print() << "\n=== Initializing Online Incremental SVD ===" << std::endl;
    amrex::Print() << "Max rank: " << online_svd_max_rank << std::endl;
    amrex::Print() << "Tolerance: " << online_svd_tolerance << std::endl;
    
    // Create online SVD solver
    online_svd = std::make_unique<IncrementalSVD>(online_svd_max_rank, online_svd_tolerance);
    
    amrex::Print() << "Online Incremental SVD initialized successfully!" << std::endl;
}

void Vidyut::update_online_svd_with_current_potential(Real time)
{
    if (!use_online_incremental_svd || !online_svd) {
        return;
    }
    
    amrex::Print() << "Updating online SVD with potential at time " << time << std::endl;
    
    // Get current potential at level 0
    const MultiFab& current_potential = phi_new[0];
    
    // DEBUG: Print potential statistics
    std::cout << "*** POTENTIAL STATISTICS ***" << std::endl;
    Real min_val = current_potential.min(0);
    Real max_val = current_potential.max(0);
    Real norm_val = current_potential.norm2();
    Real norm0_val = current_potential.norm0();
    Real norm1_val = current_potential.norm1();
    
    std::cout << "Potential min: " << std::scientific << min_val << std::endl;
    std::cout << "Potential max: " << std::scientific << max_val << std::endl;
    std::cout << "Potential L0 norm: " << std::scientific << norm0_val << std::endl;
    std::cout << "Potential L1 norm: " << std::scientific << norm1_val << std::endl;
    std::cout << "Potential L2 norm: " << std::scientific << norm_val << std::endl;
    
    // Let's also check if it's related to scaling
    int total_points = current_potential.boxArray().numPts();
    std::cout << "Total grid points: " << total_points << std::endl;
    std::cout << "Average value: " << std::scientific << norm1_val / total_points << std::endl;
    std::cout << "***************************" << std::endl;
    std::cout.flush();
    
    // For the first time step, initialize the SVD
    // Extra debug: print MultiFab structural info and what the SVD currently knows
    amrex::Print() << "  [SVD DEBUG] MultiFab nComp=" << current_potential.nComp()
                   << ", boxArray.numPts=" << current_potential.boxArray().numPts()
                   << ", nGrow=" << current_potential.nGrowVect().sum() << std::endl;
    amrex::Print() << "  [SVD DEBUG] online_svd data_size=" << online_svd->getDataSize()
                   << ", data_count=" << online_svd->getDataCount()
                   << ", current_rank=" << online_svd->getRank()
                   << ", data_scale_factor=" << online_svd->getDataScaleFactor()
                   << std::endl;

    if (online_svd->getRank() == 0) {
        amrex::Print() << "  [SVD DEBUG] Calling initialize(...) now" << std::endl;
        online_svd->initialize(current_potential);
        amrex::Print() << "Online SVD initialized with first potential field" << std::endl;
    } else {
        // Add new data to incremental SVD
        amrex::Print() << "  [SVD DEBUG] Calling addData(...) now" << std::endl;
        online_svd->addData(current_potential);
        amrex::Print() << "Added new potential field to online SVD" << std::endl;
    }
    
    // Print current status
    amrex::Print() << "Online SVD current rank: " << online_svd->getRank() << std::endl;
    if (online_svd->getRank() > 0) {
        const Vector<Real>& singular_values = online_svd->getSingularValues();
        amrex::Print() << "Largest singular value: " << singular_values[0] << std::endl;
        if (online_svd->getRank() > 1) {
            amrex::Print() << "Smallest singular value: " << singular_values[online_svd->getRank()-1] << std::endl;
        }
    }
}

void Vidyut::print_online_svd_status() const
{
    if (!use_online_incremental_svd || !online_svd) {
        return;
    }
    
    amrex::Print() << "\n=== Online Incremental SVD Status ===" << std::endl;
    online_svd->printInfo();
    amrex::Print() << "====================================" << std::endl;
}

// RHS Collection and Analysis Functions

void Vidyut::init_rhs_collection(int max_rank, Real tolerance) {
    amrex::Print() << "\n=== Initializing Potential DMDc Collection ===" << std::endl;
    amrex::Print() << "  Max rank: " << max_rank << std::endl;
    amrex::Print() << "  Tolerance: " << std::scientific << tolerance << std::endl;
    
    rhs_collection_enabled = true;
    rhs_collection_max_rank = max_rank;
    rhs_collection_tolerance = tolerance;
    
    // Clear any existing data
    rhs_data_matrix.clear();
    rhs_time_vector.clear();
    state_data_matrix.clear();
    control_input_matrix.clear();
    
    // Initialize DMD solver
    // rhs_dmd_rank meaning: -1 keep caller max_rank, 0 auto-rank, >0 fixed rank
    const int solver_rank = (rhs_dmd_rank >= 0) ? rhs_dmd_rank : max_rank;
    rhs_dmd_solver = std::make_unique<vidyut::DMDSolver>(solver_rank, tolerance);
    rhs_dmd_solver->set_diagonal_scaling_enabled(rhs_dmd_diagonal_scaling);
    rhs_dmd_solver->set_auto_rank_energy_capture(rhs_dmd_auto_rank_energy);
    rhs_dmd_solver->set_dmdc_ridge_lambda(rhs_dmd_ridge_lambda);
    rhs_dmd_solver->set_dmdc_spectral_radius_cap(rhs_dmd_spectral_radius_cap);
    
    amrex::Print() << "Potential DMDc collection initialized successfully!" << std::endl;
}

void Vidyut::collect_current_rhs_terms(Real time) {
    if (!rhs_collection_enabled) return;
    
    if (istep[0] < rhs_collection_start_step) return;
    
    amrex::Print() << "Collecting potential/control snapshots at time " << std::scientific << time 
                   << ", step " << istep[0] << std::endl;
    
    // Compute total RHS for level 0
    MultiFab rhs_total(phi_new[0].boxArray(), phi_new[0].DistributionMap(), 1, 0);
    compute_rhs_from_operators(rhs_total, 0);
    
    // Extract GLOBAL 1D profiles (MPI-reduced) to ensure full-domain dimension
    // is used by DMDc, not per-rank local chunk size.
    Vector<Real> rhs_profile = extract_solution_profile(rhs_total, 0, 0);
    Vector<Real> state_profile = extract_solution_profile(phi_new[0], 0, POT_ID);

    if (rhs_profile.empty() || state_profile.empty()) {
        amrex::Print() << "  Warning: empty profile collected, skipping snapshot." << std::endl;
        return;
    }
    if (rhs_profile.size() != state_profile.size()) {
        amrex::Print() << "  Warning: profile size mismatch rhs=" << rhs_profile.size()
                       << " state=" << state_profile.size()
                       << ", skipping snapshot." << std::endl;
        return;
    }
    
    // Store the data
    if (rhs_data_matrix.empty()) {
        // First time: determine spatial dimension
        rhs_data_matrix.resize(rhs_profile.size());
        state_data_matrix.resize(state_profile.size());
        // Control inputs for this case: boundary applied potentials at lo/hi electrodes
        control_input_matrix.resize(2);
    }

    if (rhs_data_matrix.size() != rhs_profile.size() ||
        state_data_matrix.size() != state_profile.size()) {
        amrex::Print() << "  Warning: collected profile size changed (rhs_data_matrix="
                       << rhs_data_matrix.size() << ", rhs_profile=" << rhs_profile.size()
                       << "), skipping snapshot." << std::endl;
        return;
    }
    
    // Add temporal snapshot
    for (size_t i = 0; i < rhs_profile.size(); ++i) {
        rhs_data_matrix[i].push_back(rhs_profile[i]);
        state_data_matrix[i].push_back(state_profile[i]);
    }

    // External driving term used by this case (same formula as BC application):
    // v_lo(t) = get_applied_potential(t, -1, ...), v_hi(t) = get_applied_potential(t, +1, ...)
    const int vprof_l = voltage_profile;
    const Real vfreq_l = voltage_freq;
    const Real vdur_l = voltage_dur;
    const Real vcen_l = voltage_center;
    const Real v_lo = get_applied_potential(
        time, -1, vprof_l, voltage_amp_lo[0], voltage_amp_hi[0], vfreq_l, vdur_l, vcen_l);
    const Real v_hi = get_applied_potential(
        time, +1, vprof_l, voltage_amp_lo[0], voltage_amp_hi[0], vfreq_l, vdur_l, vcen_l);
    control_input_matrix[0].push_back(v_lo);
    control_input_matrix[1].push_back(v_hi);
    
    rhs_time_vector.push_back(time);
    
    amrex::Print() << "  Collected potential snapshot: " << rhs_profile.size() 
                   << " spatial points" << std::endl;
    amrex::Print() << "  Total temporal snapshots: " << rhs_time_vector.size() << std::endl;
    amrex::Print() << "  Driving input (v_lo, v_hi): (" << v_lo << ", " << v_hi << ")" << std::endl;
}

void Vidyut::compute_rhs_from_operators(MultiFab& rhs_total, int lev) {
    // Initialize RHS to zero
    rhs_total.setVal(0.0);
    
    const Real time = t_new[lev];
    const Real dt_local = dt[lev];
    
    amrex::Print() << "  Computing RHS from operators at time " << time << std::endl;
    
    // Add Laplacian term: ∇·(ε∇φ) for Poisson equation
    // This would be the RHS of the Poisson equation ∇·(ε∇φ) = -ρ
    // For now, we'll compute a simplified RHS based on current operators
    
    // Get geometry
    const Geometry& geom = Geom(lev);
    const auto dx = geom.CellSizeArray();
    
    for (MFIter mfi(rhs_total); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const auto& phi = phi_new[lev].const_array(mfi);
        const auto& rhs = rhs_total.array(mfi);
        
        // Compute simple finite difference Laplacian as RHS approximation
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            // Second derivatives by active dimensions only
            Real lap = (phi(i+1,j,k) - 2.0*phi(i,j,k) + phi(i-1,j,k)) / (dx[0]*dx[0]);
#if (AMREX_SPACEDIM > 1)
            lap += (phi(i,j+1,k) - 2.0*phi(i,j,k) + phi(i,j-1,k)) / (dx[1]*dx[1]);
#endif
#if (AMREX_SPACEDIM > 2)
            lap += (phi(i,j,k+1) - 2.0*phi(i,j,k) + phi(i,j,k-1)) / (dx[2]*dx[2]);
#endif

            // Total Laplacian
            rhs(i,j,k) = -lap; // -∇²φ as RHS
        });
    }
    
    // Fill boundary conditions on RHS
    rhs_total.FillBoundary(geom.periodicity());
    
    amrex::Print() << "  RHS computation completed" << std::endl;
}

void Vidyut::export_rhs_data_to_files() const {
    if (!rhs_collection_enabled || rhs_data_matrix.empty()) {
        amrex::Print() << "No RHS data to export!" << std::endl;
        return;
    }
    
    amrex::Print() << "\n=== Exporting Potential/DMDc Data ===" << std::endl;
    amrex::Print() << "  Spatial points: " << rhs_data_matrix.size() << std::endl;
    amrex::Print() << "  Temporal snapshots: " << rhs_time_vector.size() << std::endl;
    
    // Export potential data matrix (primary name)
    {
        std::ofstream rhs_file("potential_data_matrix.txt");
        if (rhs_file.is_open()) {
            rhs_file << "# Potential Data Matrix: " << rhs_data_matrix.size() 
                     << " spatial points x " << rhs_time_vector.size() << " time snapshots\n";
            rhs_file << "# Format: each row represents spatial location, each column represents time\n";
            
            for (size_t i = 0; i < rhs_data_matrix.size(); ++i) {
                for (size_t j = 0; j < rhs_data_matrix[i].size(); ++j) {
                    if (j > 0) rhs_file << " ";
                    rhs_file << std::scientific << std::setprecision(12) << rhs_data_matrix[i][j];
                }
                rhs_file << "\n";
            }
            rhs_file.close();
            amrex::Print() << "Exported potential data to potential_data_matrix.txt" << std::endl;
        }
    }

    // Backward compatibility: legacy rhs_data_matrix.txt
    {
        std::ofstream rhs_file("rhs_data_matrix.txt");
        if (rhs_file.is_open()) {
            rhs_file << "# Legacy name. Content is potential data matrix in single-potential mode\n";
            for (size_t i = 0; i < rhs_data_matrix.size(); ++i) {
                for (size_t j = 0; j < rhs_data_matrix[i].size(); ++j) {
                    if (j > 0) rhs_file << " ";
                    rhs_file << std::scientific << std::setprecision(12) << rhs_data_matrix[i][j];
                }
                rhs_file << "\n";
            }
            rhs_file.close();
        }
    }
    
    // Export state data matrix  
    {
        std::ofstream state_file("state_data_matrix.txt");
        if (state_file.is_open()) {
            state_file << "# State Data Matrix: " << state_data_matrix.size() 
                       << " spatial points x " << rhs_time_vector.size() << " time snapshots\n";
            state_file << "# Format: each row represents spatial location, each column represents time\n";
            
            for (size_t i = 0; i < state_data_matrix.size(); ++i) {
                for (size_t j = 0; j < state_data_matrix[i].size(); ++j) {
                    if (j > 0) state_file << " ";
                    state_file << std::scientific << std::setprecision(12) << state_data_matrix[i][j];
                }
                state_file << "\n";
            }
            state_file.close();
            amrex::Print() << "Exported state data to state_data_matrix.txt" << std::endl;
        }
    }
    
    // Export time vector (primary name)
    {
        std::ofstream time_file("potential_time_vector.txt");
        if (time_file.is_open()) {
            time_file << "# Potential Time Vector: " << rhs_time_vector.size() << " time points\n";
            for (size_t i = 0; i < rhs_time_vector.size(); ++i) {
                time_file << std::scientific << std::setprecision(12) << rhs_time_vector[i] << "\n";
            }
            time_file.close();
            amrex::Print() << "Exported time vector to potential_time_vector.txt" << std::endl;
        }
    }

    // Backward compatibility: legacy rhs_time_vector.txt
    {
        std::ofstream time_file("rhs_time_vector.txt");
        if (time_file.is_open()) {
            time_file << "# Legacy name. Content is potential time vector in single-potential mode\n";
            for (size_t i = 0; i < rhs_time_vector.size(); ++i) {
                time_file << std::scientific << std::setprecision(12) << rhs_time_vector[i] << "\n";
            }
            time_file.close();
        }
    }

    // Export control input matrix
    {
    std::ofstream u_file("potential_control_input_matrix.txt");
        if (u_file.is_open()) {
            const int n_in = static_cast<int>(control_input_matrix.size());
            const int n_t = (n_in > 0) ? static_cast<int>(control_input_matrix[0].size()) : 0;
            u_file << "# Control Input Matrix: " << n_in << " inputs x " << n_t << " time snapshots\n";
            u_file << "# Row 0: v_lo(t), Row 1: v_hi(t)\n";
            for (int i = 0; i < n_in; ++i) {
                for (int j = 0; j < static_cast<int>(control_input_matrix[i].size()); ++j) {
                    if (j > 0) u_file << " ";
                    u_file << std::scientific << std::setprecision(12) << control_input_matrix[i][j];
                }
                u_file << "\n";
            }
            u_file.close();
            amrex::Print() << "Exported control input to potential_control_input_matrix.txt" << std::endl;
        }
    }

    // Backward compatibility: legacy control_input_matrix.txt
    {
        std::ofstream u_file("control_input_matrix.txt");
        if (u_file.is_open()) {
            u_file << "# Legacy name. Content is control inputs for potential DMDc\n";
            for (int i = 0; i < static_cast<int>(control_input_matrix.size()); ++i) {
                for (int j = 0; j < static_cast<int>(control_input_matrix[i].size()); ++j) {
                    if (j > 0) u_file << " ";
                    u_file << std::scientific << std::setprecision(12) << control_input_matrix[i][j];
                }
                u_file << "\n";
            }
            u_file.close();
        }
    }
    
    amrex::Print() << "RHS data export complete!" << std::endl;
}

void Vidyut::analyze_rhs_with_dmd() {
    if (!rhs_collection_enabled || !rhs_dmd_solver || rhs_data_matrix.empty()) {
        amrex::Print() << "Cannot perform RHS DMD analysis: insufficient data!" << std::endl;
        return;
    }
    
    amrex::Print() << "\n=== Potential DMDc Analysis ===" << std::endl;
    
    // Set data in DMD solver
    rhs_dmd_solver->set_data(rhs_data_matrix, rhs_time_vector);

    bool success = false;
    if (rhs_dmd_use_control && !control_input_matrix.empty() && rhs_time_vector.size() >= 2) {
        const int n_t = static_cast<int>(rhs_time_vector.size());
        const int n_u = static_cast<int>(control_input_matrix.size());
    vidyut::DMDSolver::Matrix u_for_dmdc(n_u);
        for (int iu = 0; iu < n_u; ++iu) {
            u_for_dmdc[iu].resize(n_t - 1, 0.0);
            const int available = static_cast<int>(control_input_matrix[iu].size());
            const int copy_n = std::min(n_t - 1, available);
            for (int k = 0; k < copy_n; ++k) {
                u_for_dmdc[iu][k] = control_input_matrix[iu][k];
            }
        }

    amrex::Print() << "Running DMDc with external driving input (boundary voltages) on POT_ID state..." << std::endl;
    // Single-potential mode: fit controlled dynamics on potential snapshots (POT_ID)
    success = rhs_dmd_solver->run_dmdc(state_data_matrix, u_for_dmdc, rhs_time_vector);
    } else {
        // Fallback: original state->RHS DMD without explicit control input
        success = rhs_dmd_solver->run_state_rhs_dmd(state_data_matrix, rhs_data_matrix, rhs_time_vector);
    }
    
    if (success) {
        // Print analysis summary
        rhs_dmd_solver->print_summary();
        
        // Analyze stability
        std::vector<int> stable_modes, unstable_modes;
        rhs_dmd_solver->analyze_stability(stable_modes, unstable_modes);
        
        // Export DMD results
        rhs_dmd_solver->export_results("rhs_dmd");
        
        amrex::Print() << "Potential DMDc analysis completed successfully!" << std::endl;
    } else {
        amrex::Print() << "Potential DMDc analysis failed!" << std::endl;
    }
}

void Vidyut::predict_future_with_dmd(int n_predict_steps) {
    if (!rhs_collection_enabled || !rhs_dmd_solver || rhs_data_matrix.empty()) {
        amrex::Print() << "Cannot perform DMD prediction: no DMD analysis available!" << std::endl;
        return;
    }
    
    amrex::Print() << "\n=== DMD Future Prediction ===" << std::endl;
    amrex::Print() << "  Predicting " << n_predict_steps << " future steps..." << std::endl;

    Real last_time = rhs_time_vector.empty() ? 0.0 : rhs_time_vector.back();
    Real dt_avg = (rhs_time_vector.size() > 1) ?
                  (rhs_time_vector.back() - rhs_time_vector[0]) / (rhs_time_vector.size() - 1) :
                  dt[0];

    vidyut::DMDSolver::Matrix future_rhs;
    Vector<Real> initial_state;
    if (!state_data_matrix.empty() && !state_data_matrix[0].empty()) {
        const int n_state = static_cast<int>(state_data_matrix.size());
        const int last_col = static_cast<int>(state_data_matrix[0].size()) - 1;
        initial_state.resize(n_state, 0.0);
        for (int i = 0; i < n_state; ++i) {
            initial_state[i] = state_data_matrix[i][last_col];
        }
    }

    if (rhs_dmd_use_control) {
        // Build known future control sequence using the same boundary driving law
    vidyut::DMDSolver::Matrix future_u(2);
        future_u[0].resize(n_predict_steps, 0.0); // v_lo
        future_u[1].resize(n_predict_steps, 0.0); // v_hi

        const int vprof_l = voltage_profile;
        const Real vfreq_l = voltage_freq;
        const Real vdur_l = voltage_dur;
        const Real vcen_l = voltage_center;

        // DMDc training uses x_{k+1} = A x_k + B u_k, where u_k aligns with current state x_k.
        // So first prediction step from last known state should use last known control at last_time.
        if (!control_input_matrix.empty() && !control_input_matrix[0].empty() &&
            static_cast<int>(control_input_matrix.size()) >= 2) {
            const int last_u = static_cast<int>(control_input_matrix[0].size()) - 1;
            if (last_u >= 0 && static_cast<int>(control_input_matrix[1].size()) > last_u) {
                future_u[0][0] = control_input_matrix[0][last_u];
                future_u[1][0] = control_input_matrix[1][last_u];
            }
        }

        for (int i = 1; i < n_predict_steps; ++i) {
            const Real future_time = last_time + i * dt_avg;
            future_u[0][i] = get_applied_potential(
                future_time, -1, vprof_l,
                voltage_amp_lo[0], voltage_amp_hi[0],
                vfreq_l, vdur_l, vcen_l);
            future_u[1][i] = get_applied_potential(
                future_time, +1, vprof_l,
                voltage_amp_lo[0], voltage_amp_hi[0],
                vfreq_l, vdur_l, vcen_l);
        }

        // Export future control sequence for reproducibility/checking
        {
            std::ofstream u_file("predicted_control_input.txt");
            if (u_file.is_open()) {
                u_file << "# Predicted control inputs: 2 x " << n_predict_steps << "\n";
                u_file << "# Row 0: v_lo(t), Row 1: v_hi(t)\n";
                for (int r = 0; r < 2; ++r) {
                    for (int c = 0; c < n_predict_steps; ++c) {
                        if (c > 0) u_file << " ";
                        u_file << std::scientific << std::setprecision(12) << future_u[r][c];
                    }
                    u_file << "\n";
                }
                u_file.close();
                amrex::Print() << "Exported future control input to predicted_control_input.txt" << std::endl;
            }
        }

        amrex::Print() << "  Using DMDc controlled prediction with known future boundary inputs." << std::endl;
    future_rhs = rhs_dmd_solver->predict_future_steps_with_control(future_u, initial_state);

        if (future_rhs.empty()) {
            amrex::Print() << "  DMDc controlled prediction returned empty; fallback to uncontrolled DMD prediction." << std::endl;
            future_rhs = rhs_dmd_solver->predict_future_steps(n_predict_steps);
        }
    } else {
        // Fallback: uncontrolled DMD prediction
        future_rhs = rhs_dmd_solver->predict_future_steps(n_predict_steps);
    }
    
    if (future_rhs.empty()) {
        amrex::Print() << "DMD prediction failed!" << std::endl;
        return;
    }
    
    // Export predicted potential data (single-potential mode)
    {
        std::ofstream pred_file("predicted_potential_data.txt");
        if (pred_file.is_open()) {
            pred_file << "# Predicted Potential Data: " << future_rhs.size() 
                     << " spatial points x " << n_predict_steps << " future steps\n";
            pred_file << "# Format: each row represents spatial location, each column represents future time\n";
            
            for (size_t i = 0; i < future_rhs.size(); ++i) {
                for (size_t j = 0; j < future_rhs[i].size(); ++j) {
                    if (j > 0) pred_file << " ";
                    pred_file << std::scientific << std::setprecision(12) << future_rhs[i][j];
                }
                pred_file << "\n";
            }
            pred_file.close();
            amrex::Print() << "Exported predicted potential to predicted_potential_data.txt" << std::endl;
        }
    }

    // Backward compatibility: also write legacy file name
    {
        std::ofstream pred_file("predicted_rhs_data.txt");
        if (pred_file.is_open()) {
            pred_file << "# Legacy file name. Content is predicted potential data in single-potential mode\n";
            pred_file << "# Predicted Potential Data: " << future_rhs.size()
                      << " spatial points x " << n_predict_steps << " future steps\n";
            for (size_t i = 0; i < future_rhs.size(); ++i) {
                for (size_t j = 0; j < future_rhs[i].size(); ++j) {
                    if (j > 0) pred_file << " ";
                    pred_file << std::scientific << std::setprecision(12) << future_rhs[i][j];
                }
                pred_file << "\n";
            }
            pred_file.close();
        }
    }
    
    // Export predicted time vector
    {
        std::ofstream time_file("predicted_time_vector.txt");
        if (time_file.is_open()) {
            time_file << "# Predicted Time Vector: " << n_predict_steps << " future time points\n";
            
            for (int i = 1; i <= n_predict_steps; ++i) {
                Real future_time = last_time + i * dt_avg;
                time_file << std::scientific << std::setprecision(12) << future_time << "\n";
            }
            time_file.close();
            amrex::Print() << "Exported predicted time vector to predicted_time_vector.txt" << std::endl;
        }
    }
    
    amrex::Print() << "DMD prediction completed! (single-potential mode)" << std::endl;
}

void Vidyut::run_prediction_simulation(int n_training_steps, int n_prediction_steps) {
    amrex::Print() << "\n=== DMD Prediction Simulation ===" << std::endl;
    amrex::Print() << "  Training steps: " << n_training_steps << std::endl;
    amrex::Print() << "  Prediction steps: " << n_prediction_steps << std::endl;
    
    // Initialize RHS collection
    init_rhs_collection(20, 1e-12);
    rhs_collection_start_step = 0;  // Start collecting from step 0
    
    amrex::Print() << "\n--- Phase 1: Training Data Collection ---" << std::endl;
    
    // Store original max_step
    int original_max_step = max_step;
    
    // Run for training steps
    max_step = n_training_steps;
    
    // Note: This would need to be integrated with the main time-stepping loop
    // For now, we assume the training data has been collected
    
    amrex::Print() << "Training phase completed with " << rhs_time_vector.size() << " snapshots" << std::endl;
    
    amrex::Print() << "\n--- Phase 2: DMD Analysis ---" << std::endl;
    
    // Perform DMD analysis on training data
    analyze_rhs_with_dmd();
    
    amrex::Print() << "\n--- Phase 3: Future Prediction ---" << std::endl;
    
    // Predict future steps
    predict_future_with_dmd(n_prediction_steps);
    
    // Restore original max_step
    max_step = original_max_step;
    
    amrex::Print() << "DMD prediction simulation completed!" << std::endl;
    amrex::Print() << "Check files: predicted_rhs_data.txt, predicted_time_vector.txt" << std::endl;
}

void Vidyut::run_iterative_dmd_prediction(int n_training_steps, int n_prediction_steps) {
    amrex::Print() << "\n=== Iterative DMD Prediction Simulation ===" << std::endl;
    amrex::Print() << "  Training steps: " << n_training_steps << std::endl;
    amrex::Print() << "  Iterative prediction steps: " << n_prediction_steps << std::endl;
    
    // Initialize solution DMD (for potential field)
    auto solution_dmd = std::make_unique<vidyut::DMDSolver>(20, 1e-12);
    
    amrex::Print() << "\n--- Phase 1: Training Data Collection ---" << std::endl;
    
    // Collect training data for potential field
    Vector<Vector<Real>> solution_data_matrix;
    Vector<Real> solution_time_vector;
    
    // Note: In a real implementation, this would be integrated with the time-stepping loop
    // For demonstration, we assume we have collected n_training_steps of solution data
    
    amrex::Print() << "Training phase would collect " << n_training_steps << " solution snapshots" << std::endl;
    
    // Simulate training data collection
    int n_spatial = 256;  // Assuming 256 spatial points
    solution_data_matrix.resize(n_spatial);
    
    for (int step = 0; step < n_training_steps; ++step) {
        Real time = step * dt[0];
        solution_time_vector.push_back(time);
        
        // Extract current solution profile (this would be from actual simulation)
        auto current_solution = extract_solution_profile(phi_new[0], 0);
        
        // Store in data matrix
        for (int i = 0; i < n_spatial; ++i) {
            if (solution_data_matrix[i].empty()) {
                solution_data_matrix[i].resize(0);
            }
            if (i < current_solution.size()) {
                solution_data_matrix[i].push_back(current_solution[i]);
            } else {
                solution_data_matrix[i].push_back(0.0);  // Pad with zeros if needed
            }
        }
    }
    
    amrex::Print() << "Training phase completed with " << solution_time_vector.size() << " snapshots" << std::endl;
    
    amrex::Print() << "\n--- Phase 2: DMD Analysis ---" << std::endl;
    
    // Perform DMD analysis on solution data
    solution_dmd->set_data(solution_data_matrix, solution_time_vector);
    bool success = solution_dmd->run_standard_dmd();
    
    if (!success) {
        amrex::Print() << "Solution DMD analysis failed!" << std::endl;
        return;
    }
    
    solution_dmd->print_summary();
    
    amrex::Print() << "\n--- Phase 3: Iterative Prediction ---" << std::endl;
    
    // Get current solution as starting point
    auto current_solution = extract_solution_profile(phi_new[0], 0);
    Real current_time = t_new[0];
    
    // Set current solution in DMD solver
    solution_dmd->set_current_solution(current_solution, current_time);
    
    // Storage for iterative predictions
    Vector<Vector<Real>> predicted_solutions;
    Vector<Real> predicted_times;
    
    amrex::Print() << "Starting iterative prediction from time " << std::scientific << current_time << std::endl;
    
    // Iterative prediction loop
    for (int pred_step = 0; pred_step < n_prediction_steps; ++pred_step) {
        amrex::Print() << "\n  Prediction step " << pred_step + 1 << "/" << n_prediction_steps << std::endl;
        
        // Predict next solution
        auto next_solution = solution_dmd->update_and_predict(current_solution, current_time);
        
        if (next_solution.empty()) {
            amrex::Print() << "    Prediction failed at step " << pred_step + 1 << std::endl;
            break;
        }
        
        // Update for next iteration
        current_time += dt[0];
        current_solution = next_solution;
        
        // Store prediction
        predicted_solutions.push_back(next_solution);
        predicted_times.push_back(current_time);
        
        // Compute prediction magnitude for monitoring
        Real magnitude = 0.0;
        for (Real val : next_solution) {
            magnitude += val * val;
        }
        amrex::Print() << "    Predicted t = " << std::scientific << current_time 
                       << ", ||x|| = " << std::sqrt(magnitude) << std::endl;
    }
    
    amrex::Print() << "\n--- Phase 4: Export Results ---" << std::endl;
    
    // Export iterative predictions
    {
        std::ofstream pred_file("iterative_predicted_solutions.txt");
        if (pred_file.is_open()) {
            pred_file << "# Iterative DMD Predicted Solutions: " << n_spatial 
                     << " spatial points x " << predicted_solutions.size() << " prediction steps\n";
            pred_file << "# Each prediction step uses the previous prediction as input\n";
            
            for (int i = 0; i < n_spatial; ++i) {
                for (size_t j = 0; j < predicted_solutions.size(); ++j) {
                    if (j > 0) pred_file << " ";
                    if (i < predicted_solutions[j].size()) {
                        pred_file << std::scientific << std::setprecision(12) << predicted_solutions[j][i];
                    } else {
                        pred_file << "0.0";
                    }
                }
                pred_file << "\n";
            }
            pred_file.close();
            amrex::Print() << "Exported iterative predictions to iterative_predicted_solutions.txt" << std::endl;
        }
    }
    
    // Export prediction times
    {
        std::ofstream time_file("iterative_predicted_times.txt");
        if (time_file.is_open()) {
            time_file << "# Iterative Prediction Times: " << predicted_times.size() << " time points\n";
            for (Real time : predicted_times) {
                time_file << std::scientific << std::setprecision(12) << time << "\n";
            }
            time_file.close();
            amrex::Print() << "Exported prediction times to iterative_predicted_times.txt" << std::endl;
        }
    }
    
    amrex::Print() << "Iterative DMD prediction completed!" << std::endl;
    amrex::Print() << "Each prediction step uses the previous DMD prediction as input." << std::endl;
}

Vector<Real> Vidyut::extract_solution_profile(const MultiFab& phi, int lev, int comp) const {
    Vector<Real> profile;
    
    // Get the domain box to know the full grid size
    const Box& domain = geom[lev].Domain();
    int nx = domain.length(0);
    
    // Extract 1D profile along x-direction at j=0, k=0
    // Need to gather data from all MPI ranks
    Vector<Real> local_profile(nx, 0.0);
    Vector<int> local_mask(nx, 0);
    
    for (MFIter mfi(phi); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const auto& phi_arr = phi.const_array(mfi);
        
        // For 1D problem, extract all x-direction data
        // For 2D/3D, extract along x at y=0, z=0
#if (AMREX_SPACEDIM == 1)
        // In 1D, just extract all points
        for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
            int idx = i - domain.smallEnd(0);
            local_profile[idx] = phi_arr(i, 0, 0, comp);
            local_mask[idx] = 1;
        }
#else
        // In 2D/3D, extract along x-direction at j=0, k=0
        int j = domain.smallEnd(1);
        int k = (AMREX_SPACEDIM == 3) ? domain.smallEnd(2) : 0;
        
        // Check if this box contains the j=j0, k=k0 line in the y-z plane
        if (j >= bx.smallEnd(1) && j <= bx.bigEnd(1) &&
            k >= bx.smallEnd(2) && k <= bx.bigEnd(2)) {
            // This box contains points on the j=j0, k=k0 line
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                int idx = i - domain.smallEnd(0);
                local_profile[idx] = phi_arr(i, j, k, comp);
                local_mask[idx] = 1;
            }
        }
#endif
    }
    
    // Gather data from all MPI ranks (in-place reduction)
    ParallelDescriptor::ReduceRealSum(local_profile.data(), nx);
    ParallelDescriptor::ReduceIntSum(local_mask.data(), nx);
    
    // Copy to output profile (data is now in local_profile/local_mask after reduction)
    // Note: each grid point should be owned by exactly one rank, so mask[i] should be 1
    profile.resize(nx);
    for (int i = 0; i < nx; ++i) {
        if (local_mask[i] > 0) {
            profile[i] = local_profile[i];  // No need to divide if each point owned by 1 rank
        } else {
            profile[i] = 0.0;
        }
    }
    
    return profile;
}

// --- Minimal POD function stubs to satisfy linker ---
void Vidyut::finalize_pod_basis()
{
    BL_PROFILE("Vidyut::finalize_pod_basis()");
    amrex::Print() << "\n=== finalize_pod_basis(): 使用完整 SVD (非 incremental) ===\n";

    // 使用收集的 collected_pod_solutions 做完整的 SVD
    if (collected_pod_solutions.empty()) {
        amrex::Print() << "finalize_pod_basis(): no snapshots collected" << std::endl;
        return;
    }

    int n_snapshots = collected_pod_solutions.size();
    int n_dof = collected_pod_solutions[0].size();

    // Build F_pod as RHS snapshots paired to solution snapshots (same coarse step),
    // so that U,Σ,V are strictly from potential SVD while K uses matched RHS columns.
    F_pod.assign(n_snapshots, Vector<Real>(n_dof, 0.0));
    int paired_rhs_count = 0;
    for (int i = 0; i < n_snapshots; ++i) {
        int rhs_idx = -1;

        // Primary: step-id matching
        if (i < static_cast<int>(collected_pod_solution_steps.size()) &&
            !collected_pod_rhs_steps.empty()) {
            const int sol_step = collected_pod_solution_steps[i];
            for (int j = 0; j < static_cast<int>(collected_pod_rhs_steps.size()); ++j) {
                if (collected_pod_rhs_steps[j] == sol_step) {
                    rhs_idx = j;
                    break;
                }
            }
        }

        // Fallback: same-index pairing when step ids are not available/missing
        if (rhs_idx < 0 && i < static_cast<int>(collected_pod_rhs.size())) {
            rhs_idx = i;
        }

        if (rhs_idx >= 0 && rhs_idx < static_cast<int>(collected_pod_rhs.size()) &&
            static_cast<int>(collected_pod_rhs[rhs_idx].size()) == n_dof) {
            F_pod[i] = collected_pod_rhs[rhs_idx];
            ++paired_rhs_count;
        }
    }
    amrex::Print() << "  Paired RHS snapshots for K build: "
                   << paired_rhs_count << " / " << n_snapshots << "\n";

    // Optional: build multiple phase-partitioned submodels and route by phase during prediction.
    if (pod_num_submodels > 1)
    {
        const int requested_models = std::max(1, pod_num_submodels);
        const int n_models = std::min(requested_models, n_snapshots);

        pod_sub_U.clear();
        pod_sub_sigma.clear();
        pod_sub_K.clear();
        pod_sub_U_matrix.clear();

        amrex::Print() << "  [POD-SUB] Building " << n_models
                       << " phase-partitioned submodels from " << n_snapshots
                       << " snapshots\n";

        auto build_one_submodel = [&](const Vector<int>& local_ids,
                                      Vector<MultiFab>& U_local,
                                      Vector<Real>& sigma_local,
                                      Vector<Vector<Real>>& K_local,
                                      Vector<Vector<Real>>& Umat_local) -> bool {
            const int local_n = static_cast<int>(local_ids.size());
            if (local_n <= 0) return false;

            // Build local snapshot matrix X_local [n_dof x local_n]
            std::vector<double> X_local(n_dof * local_n, 0.0);
            for (int i = 0; i < local_n; ++i) {
                const int global_idx = local_ids[i];
                const auto& snap = collected_pod_solutions[global_idx];
                for (int j = 0; j < n_dof; ++j) {
                    X_local[j + i * n_dof] = snap[j];
                }
            }

            // Local SVD
            char jobu = 'S';
            char jobvt = 'S';
            int m = n_dof;
            int n = local_n;
            int lda = m;
            int min_mn = std::min(m, n);

            std::vector<double> s(min_mn);
            std::vector<double> u(m * min_mn);
            std::vector<double> vt(min_mn * n);
            int ldu = m;
            int ldvt = min_mn;

            double work_query = 0.0;
            int lwork = -1;
            int info = 0;
            dgesvd_(&jobu, &jobvt, &m, &n, X_local.data(), &lda, s.data(),
                    u.data(), &ldu, vt.data(), &ldvt, &work_query, &lwork, &info);
            if (info != 0) {
                return false;
            }

            lwork = std::max(1, static_cast<int>(work_query));
            std::vector<double> work(lwork);
            dgesvd_(&jobu, &jobvt, &m, &n, X_local.data(), &lda, s.data(),
                    u.data(), &ldu, vt.data(), &ldvt, work.data(), &lwork, &info);
            if (info != 0) {
                return false;
            }

            // Mode truncation: primary by singular-value ratio, fallback by cumulative energy
            double total_energy_local = 0.0;
            for (int i = 0; i < min_mn; ++i) {
                total_energy_local += s[i] * s[i];
            }

            int n_modes = 1;
            std::string trunc_method_local = "energy";
            const double energy_target_local = static_cast<double>(pod_energy_capture_target);
            const double sigma_cut_local = static_cast<double>(pod_sigma_rel_cutoff);

            if (sigma_cut_local > 0.0 && min_mn > 0 && s[0] > 0.0) {
                int kept = 0;
                const double s0 = s[0];
                for (int i = 0; i < min_mn; ++i) {
                    const double ratio = s[i] / s0;
                    if (ratio >= sigma_cut_local) {
                        kept = i + 1;
                    } else {
                        break;
                    }
                }
                n_modes = std::max(1, kept);
                trunc_method_local = "sigma";
            } else {
                double cumulative_energy_local = 0.0;
                for (int i = 0; i < min_mn; ++i) {
                    cumulative_energy_local += s[i] * s[i];
                    n_modes = i + 1;
                    if (total_energy_local > 0.0 && (cumulative_energy_local / total_energy_local) >= energy_target_local) {
                        break;
                    }
                }
            }
            n_modes = std::max(1, std::min(n_modes, std::min(pod_max_modes, min_mn)));

            double captured_local_energy = 0.0;
            for (int i = 0; i < n_modes; ++i) {
                captured_local_energy += s[i] * s[i];
            }
            const double captured_local = (total_energy_local > 0.0)
                                              ? (captured_local_energy / total_energy_local * 100.0)
                                              : 100.0;
            amrex::Print() << "  [POD-SUB] mode selection (method=" << trunc_method_local
                           << ", sigma_cut=" << sigma_cut_local
                           << ", energy target=" << energy_target_local
                           << "): n_modes=" << n_modes
                           << " capture=" << captured_local << "%\n";

            sigma_local.resize(n_modes);
            for (int i = 0; i < n_modes; ++i) {
                sigma_local[i] = s[i];
            }

            Umat_local.assign(n_modes, Vector<Real>(n_dof, 0.0));
            for (int i = 0; i < n_modes; ++i) {
                for (int j = 0; j < n_dof; ++j) {
                    Umat_local[i][j] = u[j + i * m];
                }
            }

            // Build MultiFab modes
            U_local.resize(n_modes);
            for (int i = 0; i < n_modes; ++i) {
                U_local[i].define(grids[0], dmap[0], 1, 0);
                for (MFIter mfi(U_local[i]); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.validbox();
                    auto const& u_arr = U_local[i].array(mfi);
                    const auto lo = lbound(bx);
                    const auto hi = ubound(bx);
                    for (int ii = lo.x; ii <= hi.x; ++ii) {
#if (AMREX_SPACEDIM == 1)
                        const int global_idx = ii;
                        if (global_idx >= 0 && global_idx < m) {
                            u_arr(ii, 0, 0, 0) = u[global_idx + i * m];
                        }
#endif
                    }
                }
            }

            // Build K_local using sigma^{-1} formulation:
            //   K = U^T F V Sigma^{-1}
            // where U,Σ,V come from potential snapshots and F is RHS paired by step.
            K_local.assign(n_modes, Vector<Real>(n_modes, 0.0));
            std::vector<Real> au_vec(n_dof, 0.0);
            const Real sigma_eps = static_cast<Real>(1.0e-30);
            for (int j = 0; j < n_modes; ++j) {
                std::fill(au_vec.begin(), au_vec.end(), 0.0);
                const Real sigma_j = sigma_local[j];
                const Real inv_sigma = (std::abs(sigma_j) > sigma_eps)
                                           ? (static_cast<Real>(1.0) / sigma_j)
                                           : static_cast<Real>(0.0);
                if (inv_sigma == 0.0) {
                    amrex::Print() << "  [POD-SUB] WARNING: tiny sigma[" << j
                                   << "]=" << sigma_j
                                   << ", corresponding K column set near zero\n";
                }

                for (int t = 0; t < local_n; ++t) {
                    const int global_idx = local_ids[t];
                    if (global_idx < 0 || global_idx >= static_cast<int>(F_pod.size())) {
                        continue;
                    }
                    const auto& rhs_snap = F_pod[global_idx];
                    if (static_cast<int>(rhs_snap.size()) != n_dof) {
                        continue;
                    }
                    const Real v_tj = static_cast<Real>(vt[j + t * ldvt]);
                    const Real weight = v_tj * inv_sigma;
                    for (int idx = 0; idx < n_dof; ++idx) {
                        au_vec[idx] += rhs_snap[idx] * weight;
                    }
                }

                for (int i = 0; i < n_modes; ++i) {
                    Real dot = 0.0;
                    for (int idx = 0; idx < n_dof; ++idx) {
                        dot += Umat_local[i][idx] * au_vec[idx];
                    }
                    K_local[i][j] = dot;
                }
            }

            return true;
        };

        auto print_k_diagnostics = [&](int sm,
                                       const Vector<Real>& sigma_local,
                                       const Vector<Vector<Real>>& K_local)
        {
            const int r_loc = static_cast<int>(K_local.size());
            if (r_loc <= 0) {
                amrex::Print() << "  [POD-SUB][K] submodel " << sm << ": empty K\n";
                return;
            }

            Real fro2 = 0.0;
            Real max_abs = 0.0;
            Real inf_norm = 0.0;
            Real asym2 = 0.0;
            Real diag_min = std::numeric_limits<Real>::max();
            Real diag_max = -std::numeric_limits<Real>::max();
            for (int i = 0; i < r_loc; ++i) {
                Real row_sum = 0.0;
                for (int j = 0; j < r_loc; ++j) {
                    const Real v = K_local[i][j];
                    const Real av = std::abs(v);
                    fro2 += v * v;
                    row_sum += av;
                    max_abs = std::max(max_abs, av);
                    const Real d = v - K_local[j][i];
                    asym2 += d * d;
                }
                inf_norm = std::max(inf_norm, row_sum); // also Gershgorin upper bound for rho(K)
                diag_min = std::min(diag_min, K_local[i][i]);
                diag_max = std::max(diag_max, K_local[i][i]);
            }
            const Real fro_norm = std::sqrt(fro2);
            const Real asym_rel = (fro_norm > 0.0) ? (std::sqrt(asym2) / fro_norm) : 0.0;

            // Singular values of K to estimate numerical conditioning
            std::vector<double> K_cm(static_cast<std::size_t>(r_loc) * static_cast<std::size_t>(r_loc), 0.0);
            for (int j = 0; j < r_loc; ++j) {
                for (int i = 0; i < r_loc; ++i) {
                    K_cm[i + j * r_loc] = static_cast<double>(K_local[i][j]);
                }
            }
            std::vector<double> sK(r_loc, 0.0);
            std::vector<double> u_dummy(static_cast<std::size_t>(r_loc) * static_cast<std::size_t>(r_loc), 0.0);
            std::vector<double> vt_dummy(static_cast<std::size_t>(r_loc) * static_cast<std::size_t>(r_loc), 0.0);
            const char jobu_k = 'N';
            const char jobvt_k = 'N';
            int m_k = r_loc;
            int n_k = r_loc;
            int lda_k = r_loc;
            int ldu_k = 1;
            int ldvt_k = 1;
            int lwork_k = -1;
            int info_k = 0;
            double work_query_k = 0.0;
            dgesvd_(&jobu_k, &jobvt_k, &m_k, &n_k, K_cm.data(), &lda_k,
                    sK.data(), u_dummy.data(), &ldu_k, vt_dummy.data(), &ldvt_k,
                    &work_query_k, &lwork_k, &info_k);

            Real smax_k = 0.0;
            Real smin_k = 0.0;
            Real cond_k = 0.0;
            int rank_k = 0;
            if (info_k == 0) {
                lwork_k = std::max(1, static_cast<int>(work_query_k));
                std::vector<double> work_k(lwork_k, 0.0);
                dgesvd_(&jobu_k, &jobvt_k, &m_k, &n_k, K_cm.data(), &lda_k,
                        sK.data(), u_dummy.data(), &ldu_k, vt_dummy.data(), &ldvt_k,
                        work_k.data(), &lwork_k, &info_k);
            }

            if (info_k == 0 && !sK.empty()) {
                smax_k = static_cast<Real>(sK[0]);
                const Real tol_k = std::max(static_cast<Real>(1.0e-14), smax_k * static_cast<Real>(1.0e-12));
                smin_k = std::numeric_limits<Real>::max();
                for (double sv : sK) {
                    const Real rsv = static_cast<Real>(sv);
                    if (rsv > tol_k) {
                        ++rank_k;
                        smin_k = std::min(smin_k, rsv);
                    }
                }
                if (rank_k == 0) {
                    smin_k = 0.0;
                    cond_k = std::numeric_limits<Real>::infinity();
                } else {
                    cond_k = (smin_k > 0.0) ? (smax_k / smin_k) : std::numeric_limits<Real>::infinity();
                }
            }

            Real sigma_cond = 0.0;
            if (!sigma_local.empty()) {
                const Real smax = std::abs(sigma_local.front());
                Real smin = std::numeric_limits<Real>::max();
                for (Real sv : sigma_local) {
                    const Real asv = std::abs(sv);
                    if (asv > 1.0e-14) smin = std::min(smin, asv);
                }
                sigma_cond = (smin < std::numeric_limits<Real>::max() && smin > 0.0)
                                 ? (smax / smin)
                                 : std::numeric_limits<Real>::infinity();
            }

            amrex::Print() << "  [POD-SUB][K] submodel " << sm
                           << " r=" << r_loc
                           << " |K|_max=" << max_abs
                           << " ||K||_F=" << fro_norm
                           << " ||K||_inf=" << inf_norm
                           << " asym_rel=" << asym_rel
                           << " diag[min,max]=[" << diag_min << ", " << diag_max << "]"
                           << " rank=" << rank_k << "/" << r_loc
                           << " sigma(K)_max=" << smax_k
                           << " sigma(K)_min+=" << smin_k
                           << " cond(K)~" << cond_k
                           << " cond(Sigma_sub)~" << sigma_cond
                           << "\n";
        };

        for (int sm = 0; sm < n_models; ++sm)
        {
            // Scatter full-cycle snapshots into submodels by phase class:
            // submodel sm gets indices sm, sm+n_models, sm+2*n_models, ...
            Vector<int> local_ids;
            local_ids.reserve((n_snapshots + n_models - 1) / n_models);
            for (int idx = sm; idx < n_snapshots; idx += n_models) {
                local_ids.push_back(idx);
            }

            Vector<MultiFab> U_local;
            Vector<Real> sigma_local;
            Vector<Vector<Real>> K_local;
            Vector<Vector<Real>> Umat_local;
            const bool ok = build_one_submodel(local_ids, U_local, sigma_local, K_local, Umat_local);
            if (!ok || U_local.empty()) {
                amrex::Print() << "  [POD-SUB] WARNING: submodel " << sm
                               << " failed for scattered phase IDs (count="
                               << local_ids.size() << ")\n";
                continue;
            }

            amrex::Print() << "  [POD-SUB] submodel " << sm
                           << " built with " << local_ids.size()
                           << " scattered snapshots\n";

            print_k_diagnostics(sm, sigma_local, K_local);

            pod_sub_U.push_back(std::move(U_local));
            pod_sub_sigma.push_back(std::move(sigma_local));
            pod_sub_K.push_back(std::move(K_local));
            pod_sub_U_matrix.push_back(std::move(Umat_local));
        }

        if (!pod_sub_U.empty())
        {
            // Keep only lightweight legacy fields in sync.
            // U_pod (MultiFab container) is intentionally not copy-assigned here.
            U_pod.clear();
            U_pod.resize(1);
            U_pod[0].define(grids[0], dmap[0], 1, 0);
            U_pod[0].setVal(0.0);
            if (!pod_sub_U[0].empty()) {
                MultiFab::Copy(U_pod[0], pod_sub_U[0][0], 0, 0, 1, 0);
            }
            sigma_pod = pod_sub_sigma[0];
            K_pod = pod_sub_K[0];
            U_matrix = pod_sub_U_matrix[0];

            pod_active = true;
            pod_last_used_submodel = -1;
            amrex::Print() << "  [POD-SUB] Active submodels built: " << pod_sub_U.size()
                           << " (requested=" << requested_models << ")\n";
            return;
        }

        amrex::Print() << "  [POD-SUB] WARNING: no valid submodel built, fallback to single-model SVD\n";
    }
    
    amrex::Print() << "  Snapshots collected: " << n_snapshots << "\n";
    amrex::Print() << "  DOF per snapshot: " << n_dof << "\n";

    // 构建数据矩阵 X[n_dof x n_snapshots]
    // X[:,i] = collected_pod_solutions[i]
    std::vector<double> X(n_dof * n_snapshots);
    for (int i = 0; i < n_snapshots; ++i) {
        for (int j = 0; j < n_dof; ++j) {
            X[j + i * n_dof] = collected_pod_solutions[i][j];
        }
    }

    amrex::Print() << "  Calling LAPACK DGESVD for full SVD...\n";

    // LAPACK SVD: X = U * Sigma * V^T
    // X: n_dof x n_snapshots (column-major)
    char jobu = 'S';   // 计算前 min(m,n) 列的 U
    char jobvt = 'S';  // 计算前 min(m,n) 行的 V^T
    int m = n_dof;
    int n = n_snapshots;
    int lda = m;
    int min_mn = std::min(m, n);
    
    std::vector<double> s(min_mn);           // 奇异值
    std::vector<double> u(m * min_mn);       // U 矩阵
    std::vector<double> vt(min_mn * n);      // V^T 矩阵
    int ldu = m;
    int ldvt = min_mn;
    
    // 工作空间查询
    double work_query;
    int lwork = -1;
    int info;
    
    dgesvd_(&jobu, &jobvt, &m, &n, X.data(), &lda, s.data(),
            u.data(), &ldu, vt.data(), &ldvt, &work_query, &lwork, &info);
    
    if (info != 0) {
        amrex::Print() << "  LAPACK workspace query failed, info=" << info << "\n";
        return;
    }
    
    lwork = static_cast<int>(work_query);
    std::vector<double> work(lwork);
    
    // 实际 SVD 计算
    dgesvd_(&jobu, &jobvt, &m, &n, X.data(), &lda, s.data(),
            u.data(), &ldu, vt.data(), &ldvt, work.data(), &lwork, &info);
    
    if (info != 0) {
        amrex::Print() << "  LAPACK SVD failed, info=" << info << "\n";
        return;
    }
    
    amrex::Print() << "  LAPACK SVD completed successfully!\n";
    amrex::Print() << "  Computed " << min_mn << " singular values\n";

    // 打印奇异值
    amrex::Print() << "\n  Singular values:\n";
    for (int i = 0; i < std::min(10, min_mn); ++i) {
        amrex::Print() << "    σ[" << i << "] = " << std::scientific << s[i] << "\n";
    }
    if (min_mn > 10) {
        amrex::Print() << "    ... (" << (min_mn - 10) << " more)\n";
    }

    // 计算能量
    double total_energy = 0.0;
    for (int i = 0; i < min_mn; ++i) {
        total_energy += s[i] * s[i];
    }
    
    amrex::Print() << "\n  Energy captured by modes:\n";
    double cumulative_energy = 0.0;
    for (int i = 0; i < std::min(20, min_mn); ++i) {
        cumulative_energy += s[i] * s[i];
        double percent = cumulative_energy / total_energy * 100.0;
        amrex::Print() << "    First " << (i+1) << " modes: " << percent << "%\n";
    }

    // 模态选择：优先按奇异值相对阈值截断，回退到累计能量
    int n_modes = 1;  // 至少保留第一个模态
    std::string trunc_method = "energy";
    const double energy_target = static_cast<double>(pod_energy_capture_target);
    const double sigma_cut = static_cast<double>(pod_sigma_rel_cutoff);

    if (sigma_cut > 0.0 && min_mn > 0 && s[0] > 0.0) {
        int kept = 0;
        const double s0 = s[0];
        for (int i = 0; i < min_mn; ++i) {
            const double ratio = s[i] / s0;
            if (ratio >= sigma_cut) {
                kept = i + 1;
            } else {
                break;
            }
        }
        n_modes = std::max(1, kept);
        trunc_method = "sigma";
    } else {
        double cumulative_energy_for_select = 0.0;
        for (int i = 0; i < min_mn; ++i) {
            cumulative_energy_for_select += s[i] * s[i];
            n_modes = i + 1;
            if (total_energy > 0.0 && (cumulative_energy_for_select / total_energy) >= energy_target) {
                break;
            }
        }
    }

    // 至少使用1个模态，最多使用pod_max_modes个
    n_modes = std::max(1, std::min(n_modes, std::min(pod_max_modes, min_mn)));
    
    double final_energy_percent = 0.0;
    for (int i = 0; i < n_modes; ++i) {
        final_energy_percent += s[i] * s[i];
    }
    final_energy_percent = (total_energy > 0.0) ? (final_energy_percent / total_energy * 100.0) : 100.0;
    
    amrex::Print() << "\n  Auto-selected " << n_modes << " POD modes "
                   << "(method=" << trunc_method
                   << ", sigma_cut=" << sigma_cut
                   << ", energy target=" << energy_target
                   << ", σ_min/σ_max=" << (n_modes > 0 ? s[n_modes-1]/s[0] : 0.0)
                   << ", capturing " << final_energy_percent << "% energy)\n";

    // 存储奇异值
    sigma_pod.resize(n_modes);
    for (int i = 0; i < n_modes; ++i) {
        sigma_pod[i] = s[i];
    }

    // 存储 V (temporal coefficients)
    // V = V^T 的转置，V[n_snapshots x min_mn]
    V_pod.resize(n_modes);
    for (int i = 0; i < n_modes; ++i) {
        V_pod[i].resize(n_snapshots);
        for (int j = 0; j < n_snapshots; ++j) {
            V_pod[i][j] = vt[i + j * ldvt];  // vt 是列主序的 V^T
        }
    }

    // 存储 U_pod (spatial modes as MultiFabs)
    // U[:,i] 是第 i 个模式的空间分布
    // 注意：collected_pod_solutions是全局的，所以u矩阵也是全局的[n_dof]
    // 但MultiFab是分布式的，每个rank只填充它拥有的部分
    U_pod.resize(n_modes);
    for (int i = 0; i < n_modes; ++i) {
        // 创建 MultiFab 来存储第 i 个模式
        U_pod[i].define(grids[0], dmap[0], 1, 0);
        
        // 填充数据：U_pod[i] 对应 u 矩阵的第 i 列
        for (MFIter mfi(U_pod[i]); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            auto const& u_arr = U_pod[i].array(mfi);
            
            // 获取局部索引范围
            const auto lo = lbound(bx);
            const auto hi = ubound(bx);
            
            // 在1D中，全局索引就是x索引（因为domain从0开始）
            for (int ii = lo.x; ii <= hi.x; ++ii) {
                #if (AMREX_SPACEDIM == 1)
                    // ii 本身就是全局索引（1D情况）
                    int global_idx = ii;
                    // u 矩阵是列优先存储：u[row + col*m] = u[global_idx + i*m]
                    if (global_idx < m) {  // 安全检查
                        u_arr(ii, 0, 0, 0) = u[global_idx + i * m];
                    }
                #endif
            }
        }
    }

    // 验证U_pod的范数
    amrex::Print() << "  Verifying U_pod modes:\n";
    for (int i = 0; i < std::min(5, n_modes); ++i) {
        Real mode_norm = U_pod[i].norm2(0);
        amrex::Print() << "    U_pod[" << i << "] L2 norm = " << mode_norm << "\n";
    }
    
    // 验证SVD重构：尝试重构第一个snapshot
    // collected_pod_solutions[0] = U * Sigma * V[0,:]
    // 由于U已归一化且Sigma在V中，实际上是：collected_pod_solutions[0] = U * (Sigma .* V[0,:])
    if (n_snapshots > 0 && n_modes > 0) {
        Vector<Real> reconstructed(n_dof, 0.0);
        for (int i = 0; i < n_modes; ++i) {
            Real coeff = sigma_pod[i] * V_pod[i][0];  // σ[i] * V[0,i]
            for (int j = 0; j < n_dof; ++j) {
                reconstructed[j] += coeff * u[j + i * m];
            }
        }
        
        // 计算重构误差
        Real orig_norm = 0.0, diff_norm = 0.0;
        for (int j = 0; j < n_dof; ++j) {
            orig_norm += collected_pod_solutions[0][j] * collected_pod_solutions[0][j];
            Real diff = reconstructed[j] - collected_pod_solutions[0][j];
            diff_norm += diff * diff;
        }
        orig_norm = std::sqrt(orig_norm);
        diff_norm = std::sqrt(diff_norm);
        
        amrex::Print() << "  SVD reconstruction test (snapshot 0):\n";
        amrex::Print() << "    Original L2 norm: " << orig_norm << "\n";
        amrex::Print() << "    Reconstruction error L2: " << diff_norm << "\n";
        amrex::Print() << "    Relative error: " << (orig_norm > 0 ? diff_norm/orig_norm : 0.0) << "\n";
    }

    amrex::Print() << "finalize_pod_basis(): extracted " << n_modes << " modes from full SVD\n";
    
    // 保存U矩阵数据用于后续计算K_pod
    // U_matrix: [n_dof x n_modes]
    U_matrix.resize(n_modes);
    for (int i = 0; i < n_modes; ++i) {
        U_matrix[i].resize(n_dof);
        for (int j = 0; j < n_dof; ++j) {
            U_matrix[i][j] = u[j + i * m];
        }
    }
    
    // Build the POD stiffness matrix and activate POD prediction
    build_pod_stiffness_matrix();
}

void Vidyut::build_pod_stiffness_matrix()
{
    BL_PROFILE("Vidyut::build_pod_stiffness_matrix()");
    int r = static_cast<int>(sigma_pod.size());
    K_pod.clear();
    if (r <= 0) {
        pod_active = false;
        amrex::Print() << "build_pod_stiffness_matrix(): no POD modes found" << std::endl;
        return;
    }
    
    int n_dof = (r > 0 && !U_matrix.empty()) ? static_cast<int>(U_matrix[0].size()) : 0;
    if (n_dof <= 0) {
        pod_active = false;
        amrex::Print() << "build_pod_stiffness_matrix(): invalid POD basis dimensions\n";
        return;
    }

    amrex::Print() << "build_pod_stiffness_matrix(): Computing K_pod = U^T F V Sigma^{-1} (U,Σ,V from potential SVD)\n";
    amrex::Print() << "  r=" << r << ", n_dof=" << n_dof << "\n";

    amrex::Print() << "  [SCALING] Disabled (using physical units for φ and RHS)\n";
    
    // [VERIFICATION] 验证第一个snapshot: 检查 A*X[:,0] ≈ F[:,0]
    // 用有限差分计算 ∇²φ，与RHS比较
    if (!F_pod.empty() && !collected_pod_solutions.empty()) {
        const auto& phi_snap = collected_pod_solutions[0];  // Solution snapshot 0
        const auto& rhs_snap = F_pod[0];                    // RHS snapshot paired to solution 0
        
        // 获取网格间距 (假设均匀网格)
        const auto& dx = geom[0].CellSizeArray();
        Real dx_val = dx[0];
        
        // 计算有限差分 Laplacian: ∇²φ ≈ (φ[i+1] - 2*φ[i] + φ[i-1]) / dx²
        // 注意：边界点也满足Poisson方程，但需要用ghost cells或单边差分
        const Real dx2 = dx_val * dx_val;
        auto one_sided_laplacian = [&](const Vector<Real>& vec, int idx) -> Real {
            if (n_dof <= 2) {
                return 0.0;
            }
            if (idx > 0 && idx < n_dof - 1) {
                return (vec[idx + 1] - 2.0 * vec[idx] + vec[idx - 1]) / dx2;
            }
            if (n_dof >= 4) {
                if (idx == 0) {
                    return (2.0 * vec[0] - 5.0 * vec[1] + 4.0 * vec[2] - vec[3]) / dx2;
                }
                if (idx == n_dof - 1) {
                    return (2.0 * vec[idx] - 5.0 * vec[idx - 1] + 4.0 * vec[idx - 2] - vec[idx - 3]) / dx2;
                }
            }
            // Fallback to first-order stencil if we don't have enough points
            if (idx == 0) {
                return (vec[2] - 2.0 * vec[1] + vec[0]) / dx2;
            }
            if (idx == n_dof - 1) {
                return (vec[idx] - 2.0 * vec[idx - 1] + vec[idx - 2]) / dx2;
            }
            return 0.0;
        };

        std::vector<Real> laplacian_phi(n_dof, 0.0);
        for (int i = 0; i < n_dof; ++i) {
            laplacian_phi[i] = one_sided_laplacian(phi_snap, i);
        }
        
        // 比较 ∇²φ 和 F[:,0] (包含边界点)
        Real lap_norm = 0.0, rhs_norm = 0.0, diff_norm = 0.0;
        for (int i = 0; i < n_dof; ++i) {
            Real diff = laplacian_phi[i] - rhs_snap[i];
            lap_norm += laplacian_phi[i] * laplacian_phi[i];
            rhs_norm += rhs_snap[i] * rhs_snap[i];
            diff_norm += diff * diff;
        }
        lap_norm = std::sqrt(lap_norm);
        rhs_norm = std::sqrt(rhs_norm);
        diff_norm = std::sqrt(diff_norm);
        
        Real relative_error = (rhs_norm > 1e-14) ? (diff_norm / rhs_norm) : diff_norm;
        
        amrex::Print() << "  [VERIFICATION] Snapshot 0: A*X[:,0] vs F[:,0]\n";
        amrex::Print() << "    ||∇²φ|| = " << std::scientific << lap_norm << "\n";
        amrex::Print() << "    ||F||   = " << std::scientific << rhs_norm << "\n";
        amrex::Print() << "    ||∇²φ - F|| / ||F|| = " << relative_error << "\n";
        
        if (relative_error > 0.1) {
            amrex::Print() << "    WARNING: Large residual! RHS may not match solution snapshots!\n";
        } else {
            amrex::Print() << "    OK: Solution and RHS are consistent\n";
        }
    }
    
    K_pod.assign(r, Vector<Real>(r, 0.0));

    const int n_snapshots = static_cast<int>(F_pod.size());
    if (n_snapshots <= 0) {
        pod_active = false;
        amrex::Print() << "build_pod_stiffness_matrix(): no paired RHS snapshots (F_pod) available for Sigma^{-1} K build\n";
        return;
    }

    if (static_cast<int>(V_pod.size()) < r) {
        pod_active = false;
        amrex::Print() << "build_pod_stiffness_matrix(): V_pod dimension mismatch for Sigma^{-1} K build\n";
        return;
    }

    Vector<Vector<Real>> K_sigma(r, Vector<Real>(r, 0.0));
    Vector<Real> au_vec(n_dof, 0.0);
    const Real sigma_eps = static_cast<Real>(1.0e-30);

    for (int j = 0; j < r; ++j) {
        std::fill(au_vec.begin(), au_vec.end(), 0.0);
        const Real sigma_j = sigma_pod[j];
        const Real inv_sigma = (std::abs(sigma_j) > sigma_eps)
                                   ? (static_cast<Real>(1.0) / sigma_j)
                                   : static_cast<Real>(0.0);
        if (inv_sigma == 0.0) {
            amrex::Print() << "  [POD] WARNING: tiny sigma[" << j
                           << "]=" << sigma_j
                           << ", corresponding K column set near zero\n";
        }

        const int mode_snapshots = static_cast<int>(V_pod[j].size());
        const int use_snapshots = std::min(n_snapshots, mode_snapshots);
        for (int t = 0; t < use_snapshots; ++t) {
            const auto& rhs_snap = F_pod[t];
            if (static_cast<int>(rhs_snap.size()) != n_dof) {
                continue;
            }
            const Real weight = V_pod[j][t] * inv_sigma;
            for (int idx = 0; idx < n_dof; ++idx) {
                au_vec[idx] += rhs_snap[idx] * weight;
            }
        }

        for (int i = 0; i < r; ++i) {
            Real dot = 0.0;
            for (int idx = 0; idx < n_dof; ++idx) {
                dot += U_matrix[i][idx] * au_vec[idx];
            }
            K_sigma[i][j] = dot;
        }
    }

    // Use Sigma^{-1}-based reduced operator without forced symmetrization.
    K_pod = K_sigma;

    Real asym2 = 0.0;
    Real ref2 = 0.0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            const Real d = K_pod[i][j] - K_pod[j][i];
            asym2 += d * d;
            ref2 += K_pod[i][j] * K_pod[i][j];
        }
    }
    const Real asym_rel = (ref2 > 0.0) ? (std::sqrt(asym2) / std::sqrt(ref2)) : 0.0;

    Real k_max = 0.0;
    Real k_min = std::numeric_limits<Real>::max();
    amrex::Print() << "  K_pod diagonal: ";
    for (int i = 0; i < r; ++i) {
        if (i < 5) {
            amrex::Print() << K_pod[i][i] << " ";
        }
        for (int j = 0; j < r; ++j) {
            const Real a = std::abs(K_pod[i][j]);
            k_max = std::max(k_max, a);
            if (a > 1.0e-14) k_min = std::min(k_min, a);
        }
    }
    amrex::Print() << "\n";
    if (k_min == std::numeric_limits<Real>::max()) k_min = 0.0;

    pod_active = true;
    amrex::Print() << "build_pod_stiffness_matrix(): Built K_pod matrix " << r << "x" << r << "\n";
    amrex::Print() << "  [CHECK] K_pod asymmetry ratio = " << asym_rel << "\n";
    amrex::Print() << "  K_pod range: [" << k_min << ", " << k_max << "]\n";
}

void Vidyut::pod_predict_one_step(const MultiFab& f_current)
{
    BL_PROFILE("Vidyut::pod_predict_one_step()");
    if (!pod_active) {
        amrex::Print() << "pod_predict_one_step(): POD inactive, skipping" << std::endl;
        return;
    }

    // Default single-model references
    const Vector<MultiFab>* U_ref = &U_pod;
    const Vector<Real>* sigma_ref = &sigma_pod;
    const Vector<Vector<Real>>* K_ref = &K_pod;

    // Optional phase-based routing to submodel
    if (pod_num_submodels > 1 && !pod_sub_U.empty())
    {
        const int n_models = static_cast<int>(pod_sub_U.size());
        int routed_idx = 0;
        if (pod_prediction_global_step > 0)
        {
            if (pod_steps_per_period > 0)
            {
                const int phase_idx = (pod_prediction_global_step - 1) % std::max(1, pod_steps_per_period);
                routed_idx = phase_idx % n_models;
            }
            else
            {
                routed_idx = (pod_prediction_global_step - 1) % n_models;
            }
        }

        U_ref = &pod_sub_U[routed_idx];
        sigma_ref = &pod_sub_sigma[routed_idx];
        K_ref = &pod_sub_K[routed_idx];

        if (routed_idx != pod_last_used_submodel)
        {
            amrex::Print() << "[POD-SUB] routing step " << pod_prediction_global_step
                           << " -> submodel " << routed_idx
                           << " / " << n_models << "\n";
            pod_last_used_submodel = routed_idx;
        }
    }

    const int r = static_cast<int>(U_ref->size());  // number of POD modes
    if (r == 0) {
        amrex::Print() << "pod_predict_one_step(): No POD basis available" << std::endl;
        return;
    }

    // Diagnostic: ranges of operands used in projection a_f[i] = <U[i], rhs>
    Real rhs_min = f_current.min(0);
    Real rhs_max = f_current.max(0);
    Real rhs_l2 = f_current.norm2(0);

    Real u_min = std::numeric_limits<Real>::max();
    Real u_max = -std::numeric_limits<Real>::max();
    for (int mode = 0; mode < r; ++mode) {
        Real mode_min = (*U_ref)[mode].min(0);
        Real mode_max = (*U_ref)[mode].max(0);
        u_min = std::min(u_min, mode_min);
        u_max = std::max(u_max, mode_max);
    }

    amrex::Print() << "  [POD-PROJ-RANGE] U[min,max]=[" << u_min << ", " << u_max
                   << "] rhs[min,max,L2]=[" << rhs_min << ", " << rhs_max
                   << ", " << rhs_l2 << "]\n";
    
    amrex::Print() << "pod_predict_one_step(): Predicting with " << r << " POD modes" << std::endl;
    
    // Step 1: Project RHS onto POD modes: a_f[i] = <U_pod[i], f_current>
    Vector<Real> a_f(r, 0.0);
    for (int i = 0; i < r; ++i) {
        Real dot = 0.0;
        for (MFIter mfi(f_current); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            const auto& f_fab = f_current.array(mfi);
            const auto& u_fab = (*U_ref)[i].array(mfi);
            
            // Inner product over this box
            ParallelFor(bx, [=, &dot] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real local_prod = u_fab(i,j,k,0) * f_fab(i,j,k,0);
                Gpu::Atomic::Add(&dot, local_prod);
            });
        }
        // MPI reduce across all ranks
        ParallelDescriptor::ReduceRealSum(dot);
        a_f[i] = dot;
    }

    // Diagnostic 1: projection quality of RHS in POD space
    //   rel_proj_err = ||f - U a_f|| / ||f||
    MultiFab f_proj(f_current.boxArray(), f_current.DistributionMap(), 1, 0);
    f_proj.setVal(0.0);
    for (int i = 0; i < r; ++i) {
        MultiFab::Saxpy(f_proj, a_f[i], (*U_ref)[i], 0, 0, 1, 0);
    }
    MultiFab f_resid(f_current.boxArray(), f_current.DistributionMap(), 1, 0);
    MultiFab::Copy(f_resid, f_current, 0, 0, 1, 0);
    MultiFab::Saxpy(f_resid, -1.0, f_proj, 0, 0, 1, 0);
    const Real f_norm = f_current.norm2(0);
    const Real f_proj_resid = f_resid.norm2(0);
    const Real rel_proj_err = (f_norm > 1.0e-30) ? (f_proj_resid / f_norm) : 0.0;
    
    // Step 2: Solve reduced system: K_pod * a_phi = a_f
    Vector<Real> a_phi(r);
    
    if (K_ref->empty() || static_cast<int>(K_ref->size()) != r) {
        amrex::Print() << "  WARNING: K_pod not available, using identity\n";
        a_phi = a_f;
    } else {
        // 使用LAPACK DGESV求解线性系统
        // K_pod * a_phi = a_f
        int n = r;
        int nrhs = 1;
        std::vector<double> A_copy(n*n);
        std::vector<double> b_copy(n);
        std::vector<int> ipiv(n);
        
        // 复制K_pod到A_copy (column-major)
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                A_copy[i + j*n] = (*K_ref)[i][j];
            }
        }
        
        // 复制a_f到b_copy
        for (int i = 0; i < n; ++i) {
            b_copy[i] = a_f[i];
        }
        
        int info;
        dgesv_(&n, &nrhs, A_copy.data(), &n, ipiv.data(), b_copy.data(), &n, &info);
        
        if (info != 0) {
            amrex::Print() << "  WARNING: DGESV failed with info=" << info << ", using identity\n";
            a_phi = a_f;
        } else {
            for (int i = 0; i < r; ++i) {
                a_phi[i] = b_copy[i];
            }
        }
    }

    // Diagnostic 2: reduced-system residual
    //   rel_red_resid = ||K a_phi - a_f|| / ||a_f||
    Real af_norm2 = 0.0;
    Real aphi_norm2 = 0.0;
    Real red_resid2 = 0.0;
    for (int i = 0; i < r; ++i) {
        af_norm2 += a_f[i] * a_f[i];
        aphi_norm2 += a_phi[i] * a_phi[i];

        Real kai = 0.0;
        if (!K_ref->empty() && static_cast<int>(K_ref->size()) == r) {
            for (int j = 0; j < r; ++j) {
                kai += (*K_ref)[i][j] * a_phi[j];
            }
        } else {
            kai = a_phi[i];
        }
        const Real ri = kai - a_f[i];
        red_resid2 += ri * ri;
    }
    const Real af_norm = std::sqrt(af_norm2);
    const Real aphi_norm = std::sqrt(aphi_norm2);
    const Real red_resid = std::sqrt(red_resid2);
    const Real rel_red_resid = (af_norm > 1.0e-30) ? (red_resid / af_norm) : 0.0;
    const Real coeff_gain = (af_norm > 1.0e-30) ? (aphi_norm / af_norm) : 0.0;

    amrex::Print() << "  [POD-DIAG] rel_proj_err=" << rel_proj_err
                   << " rel_red_resid=" << rel_red_resid
                   << " ||a_f||=" << af_norm
                   << " ||a_phi||=" << aphi_norm
                   << " gain(||a_phi||/||a_f||)=" << coeff_gain
                   << "\n";
    
    amrex::Print() << "  Reduced coefficients a_phi:";
    for (int i = 0; i < r; ++i) {
        amrex::Print() << " " << a_phi[i];
    }
    amrex::Print() << std::endl;
    
    // Step 3: Reconstruct potential: phi = U_pod * a_phi
    phi_new[0].setVal(0.0, POT_ID, 1, 0);  // Zero-out the potential component only
    for (int i = 0; i < r; ++i) {
        // phi += a_phi[i] * U_pod[i]
        MultiFab::Saxpy(phi_new[0], a_phi[i], (*U_ref)[i], 0, POT_ID, 1, 0);
    }
    
    Real phi_min = phi_new[0].min(POT_ID);
    Real phi_max = phi_new[0].max(POT_ID);
    Real phi_l2 = phi_new[0].norm2(POT_ID);
    amrex::Print() << "  Reconstructed phi: min=" << phi_min 
                   << " max=" << phi_max << " L2=" << phi_l2 << std::endl;
}


