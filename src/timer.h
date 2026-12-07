
#pragma once

/*--------------------------------------------------------------------------------*/

#include "parallel_runtime.h"

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Timer{
    double start_time;
}STRUCT_TIMER;

/*--------------------------------------------------------------------------------*/

extern void TIMER_START(STRUCT_TIMER *timer);

extern void TIMER_REPORT(const STRUCT_TIMER *timer, const STRUCT_MPI *mpi, 
    const char *label);

/*--------------------------------------------------------------------------------*/
