#include "profile_inversion.h"
#include "logger.h"
#include "profile_io.h"
#include "sample_analysis.h"

#include <string.h>

/*--------------------------------------------------------------------------------*/

    /*######################################################################
      Module:
        Synchronized DREAM inversion and result preparation for one
        co-registered set of observed Stokes profiles.
    ######################################################################*/

/*--------------------------------------------------------------------------------*/

int INVERT_PROFILE(STRUCT_MPI *mpi, STRUCT_MULTIVIEW *multiview,
    STRUCT_DREAM *dream, const STRUCT_SUBSET *subset){

    /*######################################################################
      Purpose:
        Run synchronized joint DREAM inversion and sample analysis for one
        multi-view pixel while preserving zero output buffers on failure.
      Input parameters:
        mpi, MPI island and random-number state.
        multiview, observed profiles and synthesis workspaces for all views.
        dream, DREAM controls and chain state.
        subset, coordinates of the current profile.
      Output parameters:
        multiview->inversion_io, populated results, parameter quantiles,
          and sampling diagnostics on success.
      Return:
        0 on success; 1 when a profile is intentionally skipped; a negative
        value for initialization, sampling, analysis, or sample I/O failure.
    ######################################################################*/

    STRUCT_INV_IO *input = &multiview->inversion_io;
    STRUCT_PARA *params = &multiview->joint_params;

    const int result_count = params->nmodel+1;
    const int error_count = params->nmodel*2;
    memset(input->diagnostics_buffer, 0, sizeof(input->diagnostics_buffer));
    memset(input->result_buffer, 0,
        (size_t)result_count*sizeof(*input->result_buffer));
    memset(input->error_buffer, 0,
        (size_t)error_count*sizeof(*input->error_buffer));

    int status = SAMPLE_RECORD_RESET(input, dream, mpi, subset);
    if(status == 0) status = INIT_DREAM(mpi, dream, params, multiview);
    MPI_REQUIRE_SUCCESS(MPI_SYNC_STATUS(mpi->island_comm, &status),
        "synchronize profile status");

    if(status == 0){
      int dream_status = DREAM(mpi, dream, params, multiview, input, subset);
      status = dream_status < 0 ? dream_status : 0;
      MPI_REQUIRE_SUCCESS(MPI_SYNC_STATUS(mpi->island_comm, &status),
          "synchronize profile status");
    }

    if(status == 0){
      status = SAMPLE_ANALY(mpi, params, dream, input, subset);
      if(status != 0) status = -1;
      MPI_REQUIRE_SUCCESS(MPI_SYNC_STATUS(mpi->island_comm, &status),
          "synchronize profile status");
    }

    if(status < 0){
      memset(input->diagnostics_buffer, 0, sizeof(input->diagnostics_buffer));
      memset(input->result_buffer, 0,
          (size_t)result_count*sizeof(*input->result_buffer));
      memset(input->error_buffer, 0,
          (size_t)error_count*sizeof(*input->error_buffer));
      if(mpi->island_rank == 0){
        snprintf(message_buffer, sizeof(message_buffer),
            "pixel (%d, %d): %s", subset->coord[0], subset->coord[1], 
            status == -2 ? "non-finite value detected during DREAM inversion.\n"
            : "profile inversion or sample analysis failed.\n");
        LOG_ERROR(ERR_LVL_WARNING, "INVERT_PROFILE", message_buffer);
      }
    }

    return status;
}

/*--------------------------------------------------------------------------------*/
