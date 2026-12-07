
#pragma once

/*--------------------------------------------------------------------------------*/

#include <fitsio.h>
#include "me_solver.h"
#include "parallel_runtime.h"
#include "input_reader.h"
#include "dream.h"

/*--------------------------------------------------------------------------------*/

typedef struct Struct_MultiView{

    int nviews;
    STRUCT_TARGET_POSITION target;
    STRUCT_TARGET_BASIS target_basis;
    STRUCT_INV_IO inversion_io;
    STRUCT_VIEW_INPUT *view_input;
    STRUCT_STK *stokes;
    STRUCT_PARA *view_params;
    STRUCT_ME_VIEW *views;
    STRUCT_PARA joint_params;
    // Joint index of each view's first non-magnetic parameter (local index 3).
    int *model_offset;

}STRUCT_MULTIVIEW;

/*--------------------------------------------------------------------------------*/

extern int READ_WAVELENGTH(STRUCT_VIEW_INPUT *view_input,
    STRUCT_INV_IO *inversion_io, STRUCT_STK *stokes, STRUCT_MPI *mpi);

extern int READ_MULTIVIEW_WAVELENGTH(STRUCT_MULTIVIEW *multiview,
    STRUCT_MPI *mpi);

extern void READ_MULTIVIEW_PROFILE(STRUCT_MULTIVIEW *multiview,
    STRUCT_SUBSET *subset);

extern int PIXEL_ADVANCE(STRUCT_INV_IO *input, STRUCT_SUBSET *subset);

extern int CACHE_INIT(STRUCT_INV_IO *input, STRUCT_MPI *mpi, 
    const STRUCT_PARA *params, const STRUCT_MULTIVIEW *multiview);

extern void WRITE_RESULT(STRUCT_INV_IO *input, const STRUCT_SUBSET *subset,
    bool mark_complete);

extern void MODEL_PARAMETER_NAME(const STRUCT_PARA *params, int index, 
    char *name, size_t size);

extern int CLOSE_FITS_FILE(fitsfile **file_ptr);

extern int CLOSE_FILES(void);

/*--------------------------------------------------------------------------------*/
