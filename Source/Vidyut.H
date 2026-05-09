#ifndef Vidyut_H_
#define Vidyut_H_

#include <AMReX_MLMG.H>
#include <IncrementalSVD.H>
// DMD solver for RHS/state analysis
#include <DMD.H>

#include <string>
#include <limits>
#include <memory>

#ifdef AMREX_USE_HYPRE
#include <AMReX_Hypre.H>
#endif

#include <AMReX_AmrCore.H>
#include <AMReX_BCRec.H>
#include <ProbParm.H>

#include <AMReX_MLABecLaplacian.H>
#include <UnivConstants.H>
#include <VarDefines.H>

using namespace amrex;

class Vidyut : public amrex::AmrCore
{
public:
    // Truth solution output control
    int truth_output_start = 1;
    int truth_output_stop = std::numeric_limits<int>::max();
    int compare_output_enable = 0;
    int compare_output_all_species = 0;
    int compare_output_include_potential = 0;
    amrex::Vector<int> compare_species_ids;
    std::string compare_truth_prefix = "truth_comp_";
    std::string compare_pod_prefix = "pod_comp_";
    int phase_replace_potential_enable = 0;
    int phase_replace_source_cycle = 0;
    int phase_replace_target_cycle = 0;
    int phase_replace_target_cycle_end = 0;
    int phase_replace_skip_potential_solve = 0;
    ////////////////
    // public member functions

    // constructor - reads in parameters from inputs file
    //             - sizes multilevel arrays and data structures
    Vidyut();
    virtual ~Vidyut();

    // advance solution to final time
    void Evolve();

    // initializes multilevel data
    void InitData();

    // Make a new level using provided BoxArray and DistributionMapping and
    // fill with interpolated coarse level data.
    // overrides the pure virtual function in AmrCore
    virtual void MakeNewLevelFromCoarse(
        int lev,
        amrex::Real time,
        const amrex::BoxArray& ba,
        const amrex::DistributionMapping& dm) override;

    // Remake an existing level using provided BoxArray and DistributionMapping
    // and fill with existing fine and coarse data. overrides the pure virtual
    // function in AmrCore
    virtual void RemakeLevel(
        int lev,
        amrex::Real time,
        const amrex::BoxArray& ba,
        const amrex::DistributionMapping& dm) override;

    // Delete level data
    // overrides the pure virtual function in AmrCore
    virtual void ClearLevel(int lev) override;

    // Make a new level from scratch using provided BoxArray and
    // DistributionMapping. Only used during initialization. overrides the pure
    // virtual function in AmrCore
    virtual void MakeNewLevelFromScratch(
        int lev,
        amrex::Real time,
        const amrex::BoxArray& ba,
        const amrex::DistributionMapping& dm) override;

    // tag all cells for refinement
    // overrides the pure virtual function in AmrCore
    virtual void
    ErrorEst(int lev, amrex::TagBoxArray& tags, amrex::Real time, int ngrow)
        override;

    void compute_scalar_transport_flux(
        int startspec,
        int numspec,
        int lev,
        MultiFab& Sborder,
        Array<MultiFab, AMREX_SPACEDIM>& flux,
        Vector<int>& bc_lo,
        Vector<int>& bc_hi,
        Real time);

    void compute_axisym_correction(
        int startspec,
        int numspec,
        int lev,
        MultiFab& Sborder,
        MultiFab& dsdt,
        Real time);

    void compute_dsdt(
        int startspec,
        int numspec,
        int lev,
        Array<MultiFab, AMREX_SPACEDIM>& flux,
        MultiFab& rxn_src,
        MultiFab& dsdt,
        Real time,
        Real dt);

    void solve_potential(
        Real current_time,
        Vector<MultiFab>& Sborder,
        Vector<int>& bc_lo,
        Vector<int>& bc_hi,
        Vector<Array<MultiFab, AMREX_SPACEDIM>>& efield_ec);

    // Potential SVD analysis functions
    void init_potential_svd_analysis(int max_rank = 100, Real tolerance = 1e-12);
    void set_potential_svd_start_step(int start_step);
    void store_potential_at_time(const Vector<MultiFab>& potential, Real time);
    void update_potential_svd_analysis();
    void analyze_potential_modes(int max_modes_to_show = 8) const;
    void reconstruct_potential_from_svd(Vector<MultiFab>& reconstructed_potential, int num_modes = -1) const;
    void export_svd_data_to_files(const Vector<Vector<Real>>& data_matrix, const Vector<Real>& times) const;
    
    // Online incremental SVD functions
    void init_online_incremental_svd();
    void update_online_svd_with_current_potential(Real time);
    void print_online_svd_status() const;
    
    // POD snapshot collection
    Vector<Vector<Real>> collected_pod_rhs;       ///< RHS snapshots  [time][space]
    Vector<Vector<Real>> collected_pod_solutions; ///< φ snapshots    [time][space]
    Vector<int> collected_pod_rhs_steps;          ///< coarse step id per RHS snapshot
    Vector<int> collected_pod_solution_steps;     ///< coarse step id per solution snapshot

    Vector<Real> extract_solution_profile(const MultiFab& phi, int lev = 0, int comp = 0) const;

    // RHS collection and DMD analysis functions
    void init_rhs_collection(int max_rank, Real tolerance);
    void collect_current_rhs_terms(Real time);
    void compute_rhs_from_operators(MultiFab& rhs_total, int lev);
    void export_rhs_data_to_files() const;
    void analyze_rhs_with_dmd();
    void predict_future_with_dmd(int n_predict_steps);
    void run_prediction_simulation(int n_training_steps, int n_prediction_steps);
    void run_iterative_dmd_prediction(int n_training_steps, int n_prediction_steps);

    void update_explsrc_at_all_levels(
        int startspec,
        int numspec,
        Vector<MultiFab>& Sborder,
        Vector<MultiFab>& rxn_src,
        Vector<MultiFab>& expl_src,
        Vector<int>& bc_lo,
        Vector<int>& bc_hi,
        amrex::Real cur_time);

    void update_rxnsrc_at_all_levels(
        Vector<MultiFab>& Sborder,
        Vector<MultiFab>& rxn_src,
        amrex::Real cur_time);

    void implicit_solve_scalar(
        Real current_time,
        Real dt,
        int startspec,
        int numspec,
        Vector<MultiFab>& Sborder,
        Vector<MultiFab>& Sborder_old,
        Vector<MultiFab>& dsdt_expl,
        Vector<int>& bc_lo,
        Vector<int>& bc_hi,
        Vector<Array<MultiFab, AMREX_SPACEDIM>>& grad_fc);

    void solve_photoionization(
        Real current_time,
        Vector<MultiFab>& Sborder,
        Vector<int>& bc_lo,
        Vector<int>& bc_hi,
        Vector<MultiFab>& photoion_src,
        int sph_id);

    void compute_elecenergy_source(
        int lev,
        MultiFab& Sborder,
        MultiFab& rxnsrc,
        Array<MultiFab, AMREX_SPACEDIM>& efield,
        Array<MultiFab, AMREX_SPACEDIM>& gradne,
        MultiFab& dsdt,
        Real time,
        Real dt,
        int floor_jh);

    void compute_electemp_lfa(int lev, MultiFab& Sborder, amrex::Real time);

    void compute_current_den(Vector<MultiFab>& Sborder);
    void compute_integrated_currents();

    void compute_current_density_at_level(
        int lev,
        MultiFab& Sborder,
        Array<MultiFab, AMREX_SPACEDIM>& ecurrden,
        Array<MultiFab, AMREX_SPACEDIM>& icurrden);

    // compute dt from CFL considerations
    void find_time_scales(
        int lev,
        amrex::Real& dt_edrift,
        amrex::Real& dt_ediff,
        amrex::Real& dt_diel_relax);

    static ProbParm* h_prob_parm;
    static ProbParm* d_prob_parm;

    std::unique_ptr<amrex::MLABecLaplacian> linsolve_ptr;

    ////////////////
    amrex::Gpu::ManagedVector<Real> refine_phi;
    amrex::Gpu::ManagedVector<Real> refine_phigrad;
    amrex::Gpu::ManagedVector<int> refine_phi_comps;

    amrex::Vector<int> istep;     // which step?
    amrex::Vector<int> nsubsteps; // how many substeps on each level?

    // keep track of old time, new time, and time step at each level
    amrex::Vector<amrex::Real> t_new;
    amrex::Vector<amrex::Real> t_old;
    amrex::Vector<amrex::Real> dt;

    // array of multifabs to store the solution at each level of refinement
    // after advancing a level we use "swap".
    amrex::Vector<amrex::MultiFab> phi_new;
    amrex::Vector<amrex::MultiFab> phi_old;

    // this is essentially a 2*DIM integer array storing the physical boundary
    // condition types at the lo/hi walls in each direction
    amrex::Vector<BCRec> bcspec; // 1-component

    // maximum number of steps and stop time
    int max_step = std::numeric_limits<int>::max();
    amrex::Real stop_time = std::numeric_limits<amrex::Real>::max();

    amrex::Real vidyut_specscales[NUM_SPECIES] = {1.0};
    amrex::Real vidyut_potscale = 1.0;
    amrex::Real vidyut_eescale = 1.0;
    amrex::Real vidyut_timescale = 1.0;

    // if >= 0 we restart from a checkpoint
    std::string restart_chkfile = "";

    amrex::Vector<int> pot_bc_lo{ROBINBC, ROBINBC, ROBINBC};
    amrex::Vector<int> pot_bc_hi{ROBINBC, ROBINBC, ROBINBC};

    amrex::Vector<int> eden_bc_lo{ROBINBC, ROBINBC, ROBINBC};
    amrex::Vector<int> eden_bc_hi{ROBINBC, ROBINBC, ROBINBC};

    amrex::Vector<int> eenrg_bc_lo{ROBINBC, ROBINBC, ROBINBC};
    amrex::Vector<int> eenrg_bc_hi{ROBINBC, ROBINBC, ROBINBC};

    amrex::Vector<int> ion_bc_lo{ROBINBC, ROBINBC, ROBINBC};
    amrex::Vector<int> ion_bc_hi{ROBINBC, ROBINBC, ROBINBC};

    amrex::Vector<int> neutral_bc_lo{ROBINBC, ROBINBC, ROBINBC};
    amrex::Vector<int> neutral_bc_hi{ROBINBC, ROBINBC, ROBINBC};

    amrex::Vector<int> photoion_bc_lo{ROBINBC, ROBINBC, ROBINBC};
    amrex::Vector<int> photoion_bc_hi{ROBINBC, ROBINBC, ROBINBC};

    // advective cfl number - dt = cfl*dx/umax
    amrex::Real advective_cfl = 0.7;
    amrex::Real diffusive_cfl = 1.0;
    amrex::Real dielectric_cfl = 1.0;

    amrex::Real fixed_dt = 1e-12;
    int adaptive_dt = 0;
    amrex::Real dt_min = 1e-14;
    amrex::Real dt_max = 1e-9;
    amrex::Real adaptive_dt_delay = 0.0;
    amrex::Real dt_stretch = std::numeric_limits<amrex::Real>::max();

    amrex::Real linsolve_reltol = 1e-10;
    amrex::Real linsolve_abstol = 1e-10;
    amrex::Real linsolve_bot_reltol = 1e-10;
    amrex::Real linsolve_bot_abstol = -1.0;
    amrex::Real min_species_density = 1e-20;
    amrex::Real min_electron_density = 1e12;
    amrex::Real min_electron_temp = 300.0;

    amrex::Real gas_pressure = P_NTP;
    amrex::Real gas_temperature = T_NTP;

    amrex::Vector<std::string> plasma_param_names;
    amrex::Vector<std::string> allvarnames;

    int linsolve_num_pre_smooth = 2;
    int linsolve_num_post_smooth = 2;
    int linsolve_num_final_smooth = 8;
    int linsolve_num_bottom_smooth = 0;

    int linsolve_maxiter = 100;
    int linsolve_max_coarsening_level = 10;
    int bound_specden = 0;
    int hyp_order = 1;
    int ngrow_for_fillpatch = 2;
    int weno_scheme = 3; // WENO-Z by default
    int track_surf_charge = 0;
    int track_current_den = 0;

    // Include physics
    int elecenergy_solve = 0;
    int do_reactions = 1;
    int do_transport = 1;
    int do_spacechrg = 1;
    int user_defined_potential = 0;
    int user_defined_species = 0;
    int user_defined_vel = 0;
    int user_defined_photoionization = 0;
    int do_bg_reactions = 0;
    int do_photoionization = 0;
    int photoion_ID = -1;
    int multicompsolves = 0;
    int comp_ion_chunks = NUM_IONS;
    int comp_neutral_chunks = NUM_NEUTRALS;

    // Voltage options
    int voltage_profile = 0;
    amrex::Vector<amrex::Real> voltage_amp_lo{0.0, 0.0, 0.0};
    amrex::Vector<amrex::Real> voltage_amp_hi{0.0, 0.0, 0.0};
    amrex::Real voltage_freq = 1.0;
    amrex::Real voltage_dur = 0.0;
    amrex::Real voltage_center = 0.0;

    int floor_jh = 0;

    void update_cc_efields(amrex::Vector<MultiFab>& Sborder);

    void
    update_surf_charge(Vector<MultiFab>& Sborder, Real current_time, Real dt);

    // IB functions
    void
    set_solver_mask(Vector<iMultiFab>& solvermask, Vector<MultiFab>& Sborder);

    void set_explicit_fluxes_at_ib(
        int lev,
        MultiFab& rhs,
        MultiFab& acoeff,
        MultiFab& Sborder,
        Real time,
        int compid,
        int rhscompid);

    void null_bcoeff_at_ib(
        int lev,
        Array<MultiFab, AMREX_SPACEDIM>& face_bcoeff,
        MultiFab& Sborder,
        int numcomps);

    void correct_efields_ib(
        Vector<MultiFab>& Sborder,
        Vector<Array<MultiFab, AMREX_SPACEDIM>>& efield_fc,
        Real time);

#ifdef ENABLE_IB_FIELD_INTERPOLATION
    void interpolate_fields_ib(
        Vector<MultiFab>& Sborder, int startcomp, int numcomp);
#endif

    void null_field_in_covered_cells(
        Vector<MultiFab>& fld,
        Vector<MultiFab>& Sborder,
        int startcomp,
        int numcomp);

    // how often each level regrids the higher levels of refinement
    // (after a level advances that many time steps)
    int regrid_int = 2;
    int num_timestep_correctors = 1;

#ifdef AMREX_USE_HYPRE
    int use_hypre = 0;
#endif

    // plotfile prefix and frequency
    std::string plot_file{"plt"};
    int plot_int = -1;
    int plot_int_old = -1;
    amrex::Real plot_time = -1.0;

    // checkpoint prefix and frequency
    std::string chk_file{"chk"};
    int chk_int = -1;
    int chk_int_old = -1;
    amrex::Real chk_time = -1.0;

    // Electron species index
    int E_IDX = 0;

    int using_ib = 0;

    int using_LFA = 0;

    // Monitor file options
    int monitor_file_int = -1;

    int solver_verbose = 1;
    int evolve_verbose = 1;

    int track_integrated_currents = 0;
    amrex::Real integrated_currents[MAX_CURRENT_LOCS] = {0.0};
    amrex::Real integrated_current_areas[MAX_CURRENT_LOCS] = {0.0};
    int ncurrent_locs = 0;
    int current_loc_surfaces[MAX_CURRENT_LOCS] = {-1};
    int print_current_int = -1;

    // Potential history storage for SVD analysis
    int num_potential_time_levels = 200; // Store more time levels for potential SVD analysis
    Vector<Vector<MultiFab>> potential_history; // [time_level][AMR_level]
    Vector<Real> potential_time_history; // Time stamps for each stored potential
    int current_potential_index = 0; // Sequential storage index
    
    // Potential SVD analysis variables
    bool potential_svd_analysis_enabled = false;
    int potential_svd_max_rank = 100;
    Real potential_svd_tolerance = 1e-12;
    int potential_svd_current_rank = 0;
    int potential_svd_start_step = 0;  // Step to start storing SVD data
    Vector<Vector<Real>> potential_svd_U; // Left singular vectors (spatial modes)
    Vector<Real> potential_svd_sigma; // Singular values
    Vector<Vector<Real>> potential_svd_V; // Right singular vectors (temporal coefficients)
    Vector<Real> svd_mean_potential; // Mean potential field for centering
    
    // Online incremental SVD
    std::unique_ptr<IncrementalSVD> online_svd; // Online incremental SVD solver
    bool use_online_incremental_svd; // Flag for using online incremental SVD

    // RHS collection and DMD analysis members
    bool rhs_collection_enabled = false;              ///< flag: collect RHS snapshots
    int rhs_collection_max_rank = 20;                 ///< max rank for RHS DMD
    Real rhs_collection_tolerance = 1e-12;            ///< tolerance for RHS DMD
    Vector<Vector<Real>> rhs_data_matrix;             ///< RHS data matrix [space][time]
    Vector<Real> rhs_time_vector;                     ///< time stamps for RHS snapshots
    Vector<Vector<Real>> state_data_matrix;           ///< state data matrix (for state->RHS DMD)
    Vector<Vector<Real>> control_input_matrix;        ///< control input matrix [input_dim][time]
    int rhs_collection_start_step = 0;                ///< step to start RHS collection
    int rhs_training_steps = 1000;                     ///< configured training steps for RHS/DMD workflow
    int rhs_prediction_steps = 500;                    ///< configured future prediction length
    std::unique_ptr<vidyut::DMDSolver> rhs_dmd_solver; ///< DMD solver for RHS analysis
    bool rhs_dmd_use_control = true;                  ///< use DMDc with boundary driving input when available
    bool rhs_dmd_diagonal_scaling = false;            ///< Apply row-wise diagonal scaling before DMD
    Real rhs_dmd_auto_rank_energy = 0.999;            ///< Auto-rank energy capture target when rank<=0
    Real rhs_dmd_ridge_lambda = 0.0;                  ///< <=0 disabled; >0 ridge regularization in DMDc fit
    int rhs_dmd_rank = -1;                            ///< -1: keep caller rank, 0:auto, >0:fixed rank
    Real rhs_dmd_spectral_radius_cap = 0.0;           ///< <=0 disabled; >0 enforce rho(A)<=cap in DMDc

    // Last Poisson RHS computed by solve_potential, saved for POD snapshot collection
    // This is the actual rhs[0] used by the linear solver: f = -(e/eps0) * sum(z_sp * n_sp)
    amrex::MultiFab pod_last_rhs;

    // ── Finalised POD basis (filled once training is complete) ───────────────
    // U_pod : spatial modes,  size [r],  each entry is a 1-comp MultiFab
    // sigma_pod : singular values, size [r]
    // V_pod : temporal coefficients from potential SVD, size [n_snapshots][r]
    // F_pod : RHS snapshot matrix paired to potential snapshots by coarse step,
    //         size [n_snapshots][n_cells]
    Vector<MultiFab>        U_pod;      ///< Left singular vectors  (spatial, physical units)
    Vector<Real>            sigma_pod;  ///< Singular values
    Vector<Vector<Real>>    V_pod;      ///< Right singular vectors (temporal)
    Vector<Vector<Real>>    F_pod;      ///< RHS snapshots matrix   [snapshot][cell]
    Vector<Vector<Real>>    K_pod;      ///< Reduced stiffness matrix [r][r]
    Vector<Vector<Real>>    U_matrix;   ///< U matrix as array [mode][dof] for K_pod computation

    /// Extract U, Σ, V from potential snapshots and build paired RHS matrix F_pod
    /// into the pod_* members above.  Called once at the end of training.
    void finalize_pod_basis();

    /// Build K_pod from U_pod, F_pod, V_pod.  Called once after finalize_pod_basis().
    void build_pod_stiffness_matrix();

    /// Single-step POD Poisson solve.
    /// Given current RHS f (from pod_last_rhs), solves K a = Φᵀf
    /// and reconstructs φ = Σ aⱼ uⱼ into phi_new[0][POT_ID].
    void pod_predict_one_step(const MultiFab& f_current);

    /// Complete POD prediction: build RHS, predict potential, compute E-field
    /// Pure POD mode that bypasses MLMG solver entirely
    void pod_predict_potential_and_efield(
        Real current_time,
        Vector<MultiFab>& Sborder,
        amrex::Vector<int>& bc_lo,
        amrex::Vector<int>& bc_hi,
        amrex::Vector<Array<MultiFab, AMREX_SPACEDIM>>& efield_fc);

    /// Compute electric field from potential using numerical gradient.
    /// phi_pot must be a single-component MultiFab with nghost >= 1 (ghost
    /// cells filled with BC values).  efield_fc_lev is for one AMR level.
    void compute_efield_from_potential_gradient(
        amrex::MultiFab& phi_pot,
        amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& efield_fc_lev);

    /// True after finalize_pod_basis() + build_pod_stiffness_matrix() succeed.
    /// When true, Evolve replaces solve_potential with the POD solve.
    bool pod_active = false;
    bool pod_enabled = false;

    /// Counter for how many prediction steps have been written to file.
    int pod_pred_step_count = 0;

    // POD training parameters
    int pod_training_steps = 100;   ///< Number of training steps
    int pod_warmup_steps = 0;
    int pod_sample_interval = 1;
    int pod_prediction_steps = 20;  ///< Number of POD prediction steps

    int online_svd_max_rank; // Max rank for online SVD
    Real online_svd_tolerance; // Tolerance for online SVD

    // POD采样点step编号（预测周期step编号）
    std::vector<int> pod_sampled_steps;
    std::vector<int> pod_prediction_steps_list;
    int pod_prediction_cycle = 0;   ///< Which cycle to do POD prediction (默认0=不指定)
    int pod_sampling_cycle = 0;     ///< Which cycle做采样（默认0=自动=pod_warmup_steps后第一个周期）
    bool pod_predict_full_cycle = false; ///< If true, use POD for every step in prediction cycle
    int pod_num_submodels = 1;      ///< Number of phase-partitioned POD submodels (1=single model)
    Real pod_energy_capture_target = 0.999; ///< Cumulative singular-value energy target for mode truncation
    Real pod_sigma_rel_cutoff = 1.0e-3; ///< Primary mode truncation: keep modes with sigma/sigma0 >= this value; <=0 disables sigma criterion
    int pod_max_modes = 50;          ///< Global cap on retained POD modes
    int pod_steps_per_period = 0;   ///< Number of coarse steps in one driving period
    bool pod_schedule_ready = false;///< True once sampling/prediction schedule computed
    int pod_prediction_global_step = -1; ///< Current global step used by POD predictor routing
    int pod_last_used_submodel = -1;     ///< Last routed submodel index (for debug print throttling)

    // Optional multi-submodel storage (phase-partitioned POD)
    Vector<Vector<MultiFab>>        pod_sub_U;
    Vector<Vector<Real>>            pod_sub_sigma;
    Vector<Vector<Vector<Real>>>    pod_sub_K;
    Vector<Vector<Vector<Real>>>    pod_sub_U_matrix;

    /// Debug: if > 0, force-write a checkpoint at the end of this specific step number.
    /// Set via vidyut.debug_chk_step in the inputs file.
    int debug_chk_step = -1;

private:
    ////////////////
    // private member functions

    // read in some parameters from inputs file
    void ReadParameters();

    // set covered coarse cells to be the average of overlying fine cells
    void AverageDown();

    // more flexible version of AverageDown() that lets you average down across
    // multiple levels
    void AverageDownTo(int crse_lev);

    // compute a new multifab by coping in phi from valid region and filling
    // ghost cells works for single level and 2-level cases (fill fine grid
    // ghost by interpolating from coarse)
    void FillPatch(
        int lev, amrex::Real time, amrex::MultiFab& mf, int icomp, int ncomp);

    // fill an entire multifab by interpolating from the coarser level
    // this comes into play when a new level of refinement appears
    void FillCoarsePatch(
        int lev, amrex::Real time, amrex::MultiFab& mf, int icomp, int ncomp);

    // utility to copy in data from phi_old and/or phi_new into another multifab
    void GetData(
        int lev,
        amrex::Real time,
        amrex::Vector<amrex::MultiFab*>& data,
        amrex::Vector<amrex::Real>& datatime);

    // a wrapper for EstTimeStep(0
    void ComputeDt(
        amrex::Real cur_time,
        amrex::Real dt_delay,
        amrex::Real dt_edrift,
        amrex::Real dt_ediff,
        amrex::Real dt_diel_relax);

    // put together an array of multifabs for writing
    amrex::Vector<const amrex::MultiFab*> PlotFileMF() const;

    // write plotfile to disk
    void WritePlotFile(int plotfilenum) const;

    // write checkpoint file to disk
    void WriteCheckpointFile(int chkfilenum) const;

    // read checkpoint file from disk
    void ReadCheckpointFile();

    // utility to skip to next line in Header
    static void GotoNextLine(std::istream& is);

    Vector<int> bg_specid_list;

    // Creates monitor file showing the maximum domain value of all variables
    void WriteMonitorFile(amrex::Real time);
};

#endif
