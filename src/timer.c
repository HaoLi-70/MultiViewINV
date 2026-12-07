
#include "timer.h"
#include "logger.h"
#include <math.h>
#include <stdio.h>

/*--------------------------------------------------------------------------------*/

void TIMER_START(STRUCT_TIMER *timer){

    /*######################################################################
      Purpose:
        Start or restart a wall-clock timer.
      Input parameters:
        timer, timer state to initialize.
      Output parameters:
        timer, populated with the current time.
    ######################################################################*/

    timer->start_time = MPI_Wtime();
}

/*--------------------------------------------------------------------------------*/

void TIMER_REPORT(const STRUCT_TIMER *timer, const STRUCT_MPI *mpi, 
    const char *label){

    /*######################################################################
      Purpose:
        Report the maximum elapsed wall time across MPI world ranks.
      Input parameters:
        timer, a timer previously initialized by TIMER_START.
        mpi, MPI communicator, rank, and logging configuration.
        label, description printed before the elapsed time; NULL or an empty
          string selects the default label.
    ######################################################################*/

    double elapsed = MPI_Wtime()-timer->start_time;
    if(elapsed < 0.0) elapsed = 0.0;
    double global_elapsed = 0.0;

    MPI_REQUIRE_SUCCESS(MPI_Reduce(&elapsed, &global_elapsed, 1, MPI_DOUBLE,
        MPI_MAX, 0, mpi->world_comm), "reduce elapsed time");

    if(mpi->world_rank == 0 && mpi->verbose_level >= 1){
      const char *text = label && label[0] ? label : "Elapsed time";

      long long centiseconds = llround(global_elapsed*100.0);
      long long hours = centiseconds/360000;
      long long minutes = centiseconds/6000%60;
      double seconds = (centiseconds%6000)/100.0;

      if(hours > 0){
        snprintf(message_buffer, sizeof(message_buffer),
            "%s: %lld h %lld min %.2f s", text, hours, minutes, seconds);
      }else if(minutes > 0){
        snprintf(message_buffer, sizeof(message_buffer),
            "%s: %lld min %.2f s", text, minutes, seconds);
      }else{
        snprintf(message_buffer, sizeof(message_buffer),
            "%s: %.2f s", text, seconds);
      }

      LOG_WRITE(message_buffer, true, true);
      
      if(LOG_FLUSH() != 0) LOG_ERROR(ERR_LVL_WARNING, "TIMER_REPORT",
          "Failed to flush timing log.");
    }
}

/*--------------------------------------------------------------------------------*/
