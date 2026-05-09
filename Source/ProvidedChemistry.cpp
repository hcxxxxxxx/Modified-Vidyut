#include "AMReX_Vector.H"
#include <string>

// Minimal chemistry provider for tests that expect an "Electron" species.
// This mirrors the species list used by the He_RF_1d test but provides
// the full name "Electron" instead of a single-letter "E" so runtime
// lookups for "Electron" succeed.

// Provide weak fallback implementations so case-specific Chemistry.cpp
// can provide strong definitions and override these without linker
// duplicate-symbol errors.
void atomicWeight(amrex::Real* awt) __attribute__((weak));
void atomicWeight(amrex::Real* awt)
{
    awt[0] = 0.000549; // Electron
    awt[1] = 4.002602; // He
}

// get atomic weight for all elements
void CKAWT(amrex::Real* awt) __attribute__((weak));
void CKAWT(amrex::Real* awt) { atomicWeight(awt); }

// Returns the elemental composition
// of the speciesi (mdim is num of elements)
void CKNCF(int* ncf) __attribute__((weak));
void CKNCF(int* ncf)
{
    int kd = 2;
    // Zero ncf for 5 species x kd
    for (int id = 0; id < kd * 5; ++id)
    {
        ncf[id] = 0;
    }

    // Electron
    ncf[0 * kd + 0] = 1; // Electron

    // HE
    ncf[1 * kd + 1] = 1; // He

    // HEp
    ncf[2 * kd + 0] = -1; // Electron
    ncf[2 * kd + 1] = 1;  // He

    // HEm
    ncf[3 * kd + 1] = 1; // He

    // HE2m
    ncf[4 * kd + 1] = 1; // He
}

// Returns the vector of strings of element names
void CKSYME_STR(amrex::Vector<std::string>& ename) __attribute__((weak));
void CKSYME_STR(amrex::Vector<std::string>& ename)
{
    ename.resize(2);
    ename[0] = "E";
    ename[1] = "He";
}

// Returns the vector of strings of species names
void CKSYMS_STR(amrex::Vector<std::string>& kname) __attribute__((weak));
void CKSYMS_STR(amrex::Vector<std::string>& kname)
{
    kname.resize(5);
    kname[0] = "E";
    kname[1] = "HE";
    kname[2] = "HEp";
    kname[3] = "HEm";
    kname[4] = "HE2m";
}
