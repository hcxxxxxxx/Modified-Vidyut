VIDYUT_DIR ?= ../../../
AMREX_HOME ?= ../../../Submodules/amrex

PRECISION  = DOUBLE
PROFILE    = FALSE

DEBUG      = TRUE
DEBUG      = FALSE

DIM        = 2

COMP	   = gnu

USE_MPI    = TRUE
USE_OMP    = FALSE 
USE_CUDA   = FALSE

# Add LAPACK for SVD operations
LIBRARIES += -llapack -lblas

Bpack   := ./Make.package 
Blocs   := . 

include ${VIDYUT_DIR}/test/Make.vidyut
