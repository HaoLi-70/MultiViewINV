
#include "parallel_runtime.h"
#include "logger.h"

#include <stdio.h>
#include <stdlib.h>

/*--------------------------------------------------------------------------------*/

    /*######################################################################
      Module:
        MPI world initialization, balanced island construction, per-island
        DREAM chain distribution, and rank-local random-state setup.
    ######################################################################*/

/*--------------------------------------------------------------------------------*/

int MPI_SYNC_STATUS(MPI_Comm comm, int *status){

    /*######################################################################
      Purpose:
        Synchronize a status value across an MPI communicator.
      Input parameters:
        comm, communicator whose ranks participate in the synchronization.
        status, local status value; negative errors take precedence.
      Output parameters:
        status, synchronized status shared by every participating rank.
      Return:
        0 on success; -1 for invalid input or an MPI failure.
    ######################################################################*/

    if(!status || comm == MPI_COMM_NULL) return -1;

    int values[2] = {*status, *status > 0 ? -*status : 0};
    if(MPI_Allreduce(MPI_IN_PLACE, values, 2, MPI_INT, MPI_MIN, comm)
        != MPI_SUCCESS) return -1;
    *status = values[0] < 0 ? values[0] : -values[1];

    return 0;
}

/*--------------------------------------------------------------------------------*/

void MPI_REQUIRE_SUCCESS(int mpi_status, const char *operation){

    /*######################################################################
      Purpose:
        Abort the MPI job after a failed required communication operation.
      Input parameters:
        mpi_status, MPI return code to validate.
        operation, short description used in the error message.
    ######################################################################*/

    if(mpi_status == MPI_SUCCESS) return;
    
    char message[256];
    snprintf(message, sizeof(message), "MPI operation failed: %s.\n",
        operation ? operation : "unknown");

    LOG_ERROR(ERR_LVL_ERROR, "MPI_REQUIRE_SUCCESS", message);
}

/*--------------------------------------------------------------------------------*/

void MPI_RECV_EXACT(void *buffer, int count, MPI_Datatype datatype,
    int source, int tag, MPI_Comm comm, MPI_Status *status){

    /*######################################################################
      Purpose:
        Receive an MPI message and require its element count to match exactly.
      Input parameters:
        buffer, destination message buffer.
        count, expected number of elements.
        datatype, MPI datatype of each element.
        source, source rank or MPI_ANY_SOURCE.
        tag, required message tag.
        comm, communicator used for the receive.
      Output parameters:
        buffer, received message data.
        status, MPI receive status.
    ######################################################################*/

    MPI_REQUIRE_SUCCESS(
        MPI_Recv(buffer, count, datatype, source, tag, comm, status),
        "MPI_Recv");
    int received = 0;
    MPI_REQUIRE_SUCCESS(MPI_Get_count(status, datatype, &received),
        "MPI_Get_count");
    if(received != count){
      LOG_ERROR(ERR_LVL_ERROR, "MPI_RECV_EXACT",
          "MPI message has an invalid size.\n");
    }
}

/*--------------------------------------------------------------------------------*/

bool MPI_IS_ISLAND_LEADER(const STRUCT_MPI *mpi, int world_rank){

    /*######################################################################
      Purpose:
        Determine whether a world rank is a configured island leader.
      Input parameters:
        mpi, balanced island layout.
        world_rank, world rank to inspect.
      Return:
        true for an island leader; otherwise false.
    ######################################################################*/

    if(!mpi || mpi->nislands < 1 || world_rank < 0
        || world_rank >= mpi->world_size) return false;
    if(mpi->nislands == 1) return world_rank == 0;
    if(world_rank == 0) return false;
    
    int workers = mpi->world_size-1;
    int workers_per_island = workers/mpi->nislands;
    int extra_workers = workers%mpi->nislands;
    int worker_rank = world_rank-1;
    int larger_workers = (workers_per_island+1)*extra_workers;

    if(worker_rank < larger_workers){
      return worker_rank%(workers_per_island+1) == 0;
    }

    return (worker_rank-larger_workers)%workers_per_island == 0;
}

/*--------------------------------------------------------------------------------*/

int MPI_SETUP(STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Initialize the basic MPI communicator, rank, and process count.
      Input parameters:
        mpi, MPI state to initialize.
      Output parameters:
        mpi, populated with the active communicator, rank, and process count.
      Return:
        0 on success; -1 for null input or an invalid MPI execution state.
    ######################################################################*/
  
    if(!mpi) return -1;

    mpi->world_comm = MPI_COMM_WORLD;
    mpi->island_comm = mpi->world_comm;
    if(MPI_Comm_rank(mpi->world_comm, &mpi->world_rank) != MPI_SUCCESS
        || MPI_Comm_size(mpi->world_comm, &mpi->world_size) != MPI_SUCCESS
        || mpi->world_size < 1) return -1;

    return 0;
}

/*--------------------------------------------------------------------------------*/

int MPI_Init_Islands(STRUCT_MPI *mpi, int nchains){

    /*######################################################################
      Purpose:
        Divide worker ranks into balanced MPI islands and assign DREAM chains.
      Input parameters:
        mpi, basic MPI state initialized by MPI_SETUP.
        nchains, requested minimum number of DREAM chains in each island.
      Output parameters:
        mpi, populated island topology, chain range, and RNG states.
      Return:
        0 on success; -1 for MPI, allocation, or RNG initialization failure.
    ######################################################################*/
    
    int worker_count = mpi->world_size - 1;
    int island_size = mpi->requested_island_size;

    if(mpi->world_size == 1) worker_count = 1;
    if(island_size > worker_count){
      island_size = worker_count;
    }
    
    mpi->nislands = worker_count/island_size;

    if(mpi->nislands == 1){
      mpi->is_master = false;
      worker_count = mpi->world_size;
    }else{
      mpi->is_master = (mpi->world_rank == 0);
    }

    int workers_per_island = worker_count/mpi->nislands;
    int extra_workers = worker_count%mpi->nislands;

    if(mpi->nislands == 1){
      mpi->island_id = 0;
    }else if(mpi->is_master){
      mpi->island_id = -1;
    }else{
      int worker_rank = mpi->world_rank-1;
      int workers_in_larger_islands = 
        (workers_per_island+1)*extra_workers;

      if(worker_rank < workers_in_larger_islands){
        mpi->island_id = worker_rank/(workers_per_island+1);
      }else{
        mpi->island_id = extra_workers 
          +(worker_rank-workers_in_larger_islands)/workers_per_island;
      }
    }

    int mpi_status = MPI_Comm_split(mpi->world_comm,
      mpi->is_master ? MPI_UNDEFINED : mpi->island_id, mpi->world_rank, 
      &mpi->island_comm);
    if(!mpi->is_master){
      if(mpi_status == MPI_SUCCESS){
        mpi_status = MPI_Comm_rank(mpi->island_comm, &mpi->island_rank);
      }
      if(mpi_status == MPI_SUCCESS){
        mpi_status = MPI_Comm_size(mpi->island_comm, &mpi->island_size);
      }
    }

    if(mpi_status != MPI_SUCCESS) return -1;

    if(mpi->is_master){
      mpi->island_rank = -1;
      mpi->island_size = 0;
      mpi->rank_rng = NULL;
      mpi->chains_per_rank = 0;
      mpi->total_chains = 0;
      return 0;
    }

    mpi->chains_per_rank = (nchains+mpi->island_size-1)
      /mpi->island_size;

    mpi->chain_begin = mpi->chains_per_rank*mpi->island_rank;
    mpi->chain_end = mpi->chain_begin+mpi->chains_per_rank-1;
    mpi->total_chains = mpi->chains_per_rank*mpi->island_size;

    mpi->rank_rng = (STRUCT_RNGState *)calloc(1, sizeof(*mpi->rank_rng));
    if(!mpi->rank_rng) return -1;
    if(RNG_INIT(mpi->rank_rng, mpi->world_rank) != 0){
      free(mpi->rank_rng);
      mpi->rank_rng = NULL;
      return -1;
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/
