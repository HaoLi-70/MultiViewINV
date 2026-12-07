
#pragma once

/*--------------------------------------------------------------------------------*/

#include "me_solver.h"
#include "input_reader.h"
#include "dream.h"

/*--------------------------------------------------------------------------------*/

//profile_io.h
typedef struct Struct_MultiView STRUCT_MULTIVIEW;

/*--------------------------------------------------------------------------------*/

extern int INIT_INV_MULTIVIEW(STRUCT_MULTIVIEW *multiview, STRUCT_DREAM *dream, 
    STRUCT_MPI *mpi, STRUCT_SUBSET *subset);

/*--------------------------------------------------------------------------------*/
