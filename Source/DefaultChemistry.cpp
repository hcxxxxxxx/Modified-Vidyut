// Fallback weak definition for CKSYMS_STR used by PlasmaChem.
// Some tests provide their own Chemistry.cpp that defines this symbol.
// We provide a weak default so the top-level build can link even if the
// test-specific Chemistry.cpp isn't aggregated into the final link list.

#include <AMReX_Vector.H>
#include <string>

// Provide a weak symbol so a test-specific (strong) definition will override it.
void CKSYMS_STR(amrex::Vector<std::string>& kname) __attribute__((weak));
void CKSYMS_STR(amrex::Vector<std::string>& kname)
{
    // Default: return an empty list of species names.
    kname.resize(0);
}
