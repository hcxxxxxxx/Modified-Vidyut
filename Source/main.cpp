#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <Vidyut.H>
#include <Chemistry.H>
#include <PlasmaChem.H>

using namespace amrex;

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);

    {
        // timer for profiling
        BL_PROFILE_VAR("main()", pmain);

        // wallclock time
        const Real strt_total = amrex::second();

        plasmachem::init();
        // constructor - reads in parameters from inputs file
        //             - sizes multilevel arrays and data structures
        Vidyut vidyut_obj;

        // initialize AMR data
        vidyut_obj.InitData();
        
        // Initialize online incremental SVD
        vidyut_obj.init_online_incremental_svd();

        // wallclock time
        const Real strt_evolve = amrex::second();

        // advance solution to final time
        vidyut_obj.Evolve();

        // wallclock time
        Real end_evolve = amrex::second() - strt_evolve;

        // Print final online SVD status
        vidyut_obj.print_online_svd_status();

        // Finalise POD basis if not already done inside Evolve
        // (happens when max_step is reached before pod_training_steps valid snapshots were collected)
        if (!vidyut_obj.U_pod.empty() && !vidyut_obj.pod_active) {
            vidyut_obj.build_pod_stiffness_matrix();
        } else if (vidyut_obj.U_pod.empty()) {
            vidyut_obj.finalize_pod_basis();
        }

        // wallclock time
        Real end_total = amrex::second() - strt_total;

        // print wallclock time
        ParallelDescriptor::ReduceRealMax(
            end_total, ParallelDescriptor::IOProcessorNumber());
        amrex::Print() << "\nEvolve_Time: " << ParallelDescriptor::NProcs()
                       << "\t" << end_total << '\n';
        amrex::Print() << "\nTotal_Time: " << ParallelDescriptor::NProcs()
                       << "\t" << end_total << '\n';

        // destroy timer for profiling
        BL_PROFILE_VAR_STOP(pmain);

        plasmachem::close();
    }

    amrex::Finalize();
}
