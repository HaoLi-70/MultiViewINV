
#include "profile_io.h"
#include "logger.h"
#include <fitsio.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*--------------------------------------------------------------------------------*/

    /*######################################################################
      Module:
        FITS profile input, wavelength and noise handling, inversion
        cache management, distributed samples, and FITS result output.
    ######################################################################*/

/*--------------------------------------------------------------------------------*/

#define IO_VERBOSE(lvl, ...)                                           \
    do{                                                                \
      if(mpi->verbose_level>=lvl){                                     \
        snprintf(message_buffer, sizeof(message_buffer), __VA_ARGS__); \
        LOG_WRITE(message_buffer, true, true);                         \
      }                                                                \
    }while(0)

#define IO_ERROR(...) IO_FAIL(__VA_ARGS__)

#define CACHE_MAGIC "mci2"

static FILE *cache_file = NULL;
static fitsfile *obs_file = NULL;
static fitsfile *res_file = NULL;
static fitsfile *profile_files[MAX_VIEWS] = {0};

/*--------------------------------------------------------------------------------*/

static _Noreturn void IO_FAIL(const char *format, ...){

    /*######################################################################
      Purpose:
        Report a fatal I/O error on the failing rank and abort execution.
      Input parameters:
        format, printf-style diagnostic format.
        ..., arguments required by the format string.
    ######################################################################*/

    char message[2000];
    va_list args;
    va_start(args, format);
    vsnprintf(message, sizeof(message), format, args);
    va_end(args);

    LOG_ERROR(ERR_LVL_ERROR, "IO", message);
    ABORTED();

}

/*--------------------------------------------------------------------------------*/

static void MODEL_PARAMETER_KEY(int index, char key[9]){

    /*######################################################################
      Purpose:
        Build a classic FITS keyword for one model parameter.
      Input parameters:
        index, model parameter index in the range 0 through 99999.
      Output parameters:
        key, null-terminated keyword PAR000 through PAR99999.
    ######################################################################*/

    if(index < 0 || index > 99999){
      IO_ERROR("model parameter index %d cannot be stored in a FITS "
          "keyword.\n", index);
    }

    snprintf(key, 9, "PAR%03u", (unsigned int)index);
}

/*--------------------------------------------------------------------------------*/

void MODEL_PARAMETER_NAME(const STRUCT_PARA *params, int index, 
    char *name, size_t size){

    /*######################################################################
      Purpose:
        Build the FITS column name for one dynamic model parameter.
      Input parameters:
        params, model layout and magnetic parameterization.
        index, model parameter index.
        size, capacity of the destination string.
      Output parameters:
        name, null-terminated parameter name.
    ######################################################################*/

    if(params->nviews > 0 && params->model_view[index] >= 0
        && params->view_params){
      int iview = params->model_view[index];
      int local_index = params->model_local[index];
      char local_name[48];
      MODEL_PARAMETER_NAME(&params->view_params[iview], local_index,
          local_name, sizeof(local_name));
      if(params->nviews == 1){
        snprintf(name, size, "%s", local_name);
      }else{
        snprintf(name, size, "view%d_%s", iview, local_name);
      }
      return;
    }

    switch(params->kind[index]){
      case PARAM_B0:
        snprintf(name, size, "Bz");
        return;
      case PARAM_B1:
        snprintf(name, size, "Bx");
        return;
      case PARAM_B2:
        snprintf(name, size, "By");
        return;
      case PARAM_VLOS:
        snprintf(name, size, "Vlos");
        return;
      default:
        break;
    }

    for(int iline=0; iline<params->nlines; iline++){
      const STRUCT_MELINE *line = &params->lines[iline];
      if(index == line->dopp_index){
        snprintf(name, size, "line%d_Dopp", iline);
        return;
      }
      if(index == line->damp_index){
        snprintf(name, size, "line%d_Damp", iline);
        return;
      }
      if(index == line->eta_index){
        snprintf(name, size, "line%d_Eta", iline);
        return;
      }
    }

    for(int iregion=0; iregion<params->nregions; iregion++){
      const STRUCT_REGION *region = &params->regions[iregion];
      if(index == region->continuum_index){
        snprintf(name, size, "region%d_Continuum", iregion);
        return;
      }
      if(index == region->beta_index){
        snprintf(name, size, "region%d_Beta", iregion);
        return;
      }
    }

    snprintf(name, size, "parameter%d", index);
}

/*--------------------------------------------------------------------------------*/

int CLOSE_FITS_FILE(fitsfile **file_ptr){

    /*######################################################################
      Purpose:
        Close a FITS file and clear its handle.
      Input parameters:
        file_ptr, address of the FITS file handle.
      Output parameters:
        file_ptr, set to NULL after attempting to close an open file.
      Return:
        CFITSIO status code; 0 if the handle was already NULL.
    ######################################################################*/

    if(*file_ptr){
      int status = 0;
      fits_close_file(*file_ptr, &status);
      *file_ptr = NULL;
      if(status){ 
        LOG_ERROR(ERR_LVL_WARNING, "CLOSE_FITS_FILE", 
          "Error closing FITS file \n");
        return status;
      }
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/

static int CLOSE_STD_FILE(FILE **file_ptr){

    /*######################################################################
      Purpose:
        Close a standard C file and clear its handle.
      Input parameters:
        file_ptr, address of the file handle.
      Output parameters:
        file_ptr, set to NULL after closing.
      Return:
        0 on success; EOF when closing or flushing fails.
    ######################################################################*/

    if(!file_ptr || !*file_ptr) return 0;
    int status = fclose(*file_ptr);
    *file_ptr = NULL;
    return status;
}

/*--------------------------------------------------------------------------------*/

int READ_WAVELENGTH(STRUCT_VIEW_INPUT *view_input,
    STRUCT_INV_IO *input, STRUCT_STK *stokes, STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Read the wavelength grid and initialize profile dimensions.
      Input parameters:
        view_input, observation FITS and wavelength-file paths for this view.
        input, requested solution region.
        stokes, Stokes-profile state to initialize.
        mpi, MPI communicator and rank information.
      Output parameters:
        input, validated data dimensions and solution region.
        stokes, allocated wavelength grid and profile dimensions.
      Return:
        0 on success.
    ######################################################################*/

    // CFITSIO status value MUST be initialized to zero!
    // number of the HDUs, the bit of each pixel, the number of axes
    int status = 0, bitpix, naxis, any_null = 0;
    // the length of each axis, the first pixel
    long naxes[4];

    long fits_first_pixel[4] = {1, 1, 1, 1};
    double null_value = NAN;

    fitsfile *fptr_wav = NULL;
  
    if(mpi->world_rank==0){

      IO_VERBOSE(2, "\n -- reading the wavelength -- \n");

      fits_open_file(&obs_file, view_input->data_path, 
          READONLY, &status);
      if(status) IO_ERROR("error in opening the data file: " 
          "status = %d \n", status);   

      fits_open_file(&fptr_wav, view_input->wavelength_path, READONLY,
          &status);
      if(status) IO_ERROR("error in opening the wavelength file: " 
          "status = %d \n", status);   

      // get the dimension of the data hdu
      fits_get_img_dim(obs_file, &naxis, &status);
      if(status) IO_ERROR("error in getting the dimension of "
          "the data hdu: status = %d \n", status);   

      if(naxis<3 || naxis>4){ 
        IO_ERROR("wrong dimension of the data hdu.\n"); 
      }

      // get the size of each dimension 
      fits_get_img_size(obs_file, naxis, naxes, &status);
      if(status) IO_ERROR("error in getting the size of the data hdu: " 
          "status = %d \n", status);   
      if(naxes[1]!=4) IO_ERROR("wrong size of the data hdu.\n");         

      if(naxes[0] < 1 || naxes[0] > INT_MAX/4 
          || naxes[2] < 1 || naxes[2] > INT_MAX 
          || (naxis == 4 && (naxes[3] < 1 || naxes[3] > INT_MAX))){
        IO_ERROR("profile dimensions exceed the supported integer range " 
            "(nw must be at most INT_MAX/4).\n");
      }

      stokes->nw = (int)naxes[0];
      stokes->profile_count = (size_t)stokes->nw*4;
      input->nx = (int)naxes[2];

      if(naxis==3){
        input->ny = 1;        
      }else{
        input->ny = (int)naxes[3];
      }
      if((long long)input->nx*input->ny > INT_MAX){
        IO_ERROR("the number of image pixels exceeds the supported range.\n");
      }

      if(stokes->noise_mode == NOISE_PER_PIXEL
          || stokes->noise_mode == NOISE_GLOBAL){
        int nhdus = 0;
        fits_get_num_hdus(obs_file, &nhdus, &status);
        if(status || nhdus < 2) IO_ERROR(
            "noise mode requires an image in HDU 2.\n");
        fits_movabs_hdu(obs_file, 2, NULL, &status);
        fits_get_img_dim(obs_file, &naxis, &status);
        if(status || naxis < 1 || naxis > 4) IO_ERROR(
            "noise HDU must have between one and four dimensions.\n");
        fits_get_img_size(obs_file, naxis, naxes, &status);
        if(status) IO_ERROR("error reading the noise HDU dimensions.\n");

        if(stokes->noise_mode == NOISE_GLOBAL){
          if(naxis != 2 || naxes[0] != stokes->nw || naxes[1] != 4){
            IO_ERROR("GLOBAL noise HDU must have dimensions [nw, 4].\n");
          }
          stokes->noise = malloc(stokes->profile_count
              *sizeof(*stokes->noise));

          if(!stokes->noise){
            IO_ERROR("cannot allocate the global noise array.\n");
          }

          long first[2] = {1, 1};
          fits_read_pix(obs_file, TDOUBLE, first, (int)stokes->profile_count, 
              &null_value, stokes->noise, &any_null, &status);

          if(status) IO_ERROR("error reading the global noise HDU.\n");

          for(size_t index=0; index<stokes->profile_count; index++){
            if(!isfinite(stokes->noise[index])
                || stokes->noise[index] <= 0.0){
              IO_ERROR("GLOBAL noise values must be finite and positive.\n");
            }
          }
        }else{
          bool valid_3d = naxis == 3 && input->ny == 1 
              && naxes[0] == stokes->nw && naxes[1] == 4 
              && naxes[2] == input->nx;
          bool valid_4d = naxis == 4 && naxes[0] == stokes->nw 
              && naxes[1] == 4 && naxes[2] == input->nx 
              && naxes[3] == input->ny;

          if(!valid_3d && !valid_4d) IO_ERROR(
              "PIXEL noise HDU must match the profile dimensions.\n");
        }

        if(status) IO_ERROR("error reading the noise HDU.\n");
        fits_movabs_hdu(obs_file, 1, NULL, &status);
      }
    }

    MPI_REQUIRE_SUCCESS(MPI_Bcast(&input->nx, 1, MPI_INT, 0,
        MPI_COMM_WORLD), "broadcast image width");
    MPI_REQUIRE_SUCCESS(MPI_Bcast(&input->ny, 1, MPI_INT, 0,
        MPI_COMM_WORLD), "broadcast image height");

    // check the solution box
    if(input->sol_box[0][0] < 0) input->sol_box[0][0] = 0;
    if(input->sol_box[0][0] >= input->nx) input->sol_box[0][0] = input->nx-1;
    if(input->sol_box[0][1] < 0) input->sol_box[0][1] = input->nx-1;
    if(input->sol_box[0][1] >= input->nx) input->sol_box[0][1] = input->nx-1;
    if(input->sol_box[1][0] < 0) input->sol_box[1][0] = 0;
    if(input->sol_box[1][0] >= input->ny) input->sol_box[1][0] = input->ny-1;
    if(input->sol_box[1][1] < 0) input->sol_box[1][1] = input->ny-1;
    if(input->sol_box[1][1] >= input->ny) input->sol_box[1][1] = input->ny-1;
    if(input->sol_box[0][0] > input->sol_box[0][1] 
        || input->sol_box[1][0] > input->sol_box[1][1]){
      if(mpi->world_rank == 0) IO_ERROR(
          "sol_box start coordinates must not exceed the end coordinates.\n");
      return -1;
    }

    if(mpi->world_rank==0){

      // get the type of the hdu
      fits_get_img_type(obs_file, &bitpix, &status);
      if(status) IO_ERROR("error in getting the data type " 
          "of data hdu: status = %d \n", status);   
      
      if(bitpix != SHORT_IMG && bitpix != FLOAT_IMG 
          && bitpix != DOUBLE_IMG){
        IO_ERROR("error in the data type of data hdu: " 
            "bitpix = %d.\n", bitpix);
      }
      
      // get the dimension of the wavlength hdu
      fits_get_img_dim(fptr_wav, &naxis, &status);
      if(status) IO_ERROR("error in getting the dimension " 
          "of wavelength hdu: status = %d \n", status);   
      if(naxis!=1) IO_ERROR("error in the dimension of " 
          "wavelength hdu.\n");

      // get the size of the wavelength 
      fits_get_img_size(fptr_wav, naxis, naxes, &status);
      if(status) IO_ERROR("error in getting the size of " 
          "the wavelength: status = %d \n", status);   
      if(stokes->nw!=naxes[0]) IO_ERROR("wavelength is not " 
          "consistent with the profile.\n");
      
      // get the type of the hdu
      fits_get_img_type(fptr_wav, &bitpix, &status);
      if(status) IO_ERROR("error in getting the data type of " 
          "the wavelength hdu: status = %d \n", status);   

      stokes->wavelength = malloc((size_t)stokes->nw
          *sizeof(*stokes->wavelength));
      if(!stokes->wavelength) IO_ERROR("cannot allocate wavelength array.\n");

      if(bitpix==-32 || bitpix==-64){
        fits_read_pix(fptr_wav, TDOUBLE, fits_first_pixel, stokes->nw,
            &null_value, stokes->wavelength, &any_null, &status);     
      }else{
        free(stokes->wavelength);
        IO_ERROR("error in the data type of the wavelength hdu.\n");
      }
      if(status) IO_ERROR("error in reading the wavelength: " 
          "status = %d \n", status);   

      status = CLOSE_FITS_FILE(&fptr_wav);
      if(status) IO_ERROR("error in closing the wavelength file: " 
          "status = %d \n", status);   

      status = CLOSE_FITS_FILE(&obs_file);
      if(status) IO_ERROR("error in closing the data file: " 
          "status = %d \n", status);
      if(stokes->nw < 5){
        IO_ERROR("at least five wavelength samples are required.\n");
      }
      for(int iw=0; iw<stokes->nw; iw++){
        if(!isfinite(stokes->wavelength[iw])){
          IO_ERROR("wavelength samples must be finite.\n");
        }
        if(iw > 0 && stokes->wavelength[iw] <= stokes->wavelength[iw-1]){
          IO_ERROR("wavelength samples must be strictly increasing.\n");
        }
      }
    }

    MPI_REQUIRE_SUCCESS(MPI_Bcast(&stokes->nw, 1, MPI_INT, 0,
        MPI_COMM_WORLD), "broadcast wavelength count");
    stokes->profile_count = (size_t)stokes->nw*4;

    if(mpi->world_rank != 0){
      stokes->wavelength = malloc((size_t)stokes->nw*sizeof(*stokes->wavelength));
      if(!stokes->wavelength) IO_ERROR("cannot allocate wavelength array.\n");
      if(stokes->noise_mode == NOISE_GLOBAL){
        stokes->noise = malloc(stokes->profile_count*sizeof(*stokes->noise));
        if(!stokes->noise) IO_ERROR("cannot allocate global noise array.\n");
      }
    }

    MPI_REQUIRE_SUCCESS(MPI_Bcast(stokes->wavelength, stokes->nw, MPI_DOUBLE,
        0, MPI_COMM_WORLD), "broadcast wavelengths");

    if(stokes->noise_mode == NOISE_GLOBAL){
      MPI_REQUIRE_SUCCESS(MPI_Bcast(stokes->noise, (int)stokes->profile_count,
          MPI_DOUBLE, 0, MPI_COMM_WORLD), "broadcast global noise");
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/

static void READ_PROFILE(fitsfile *file, STRUCT_STK *stokes,
    const STRUCT_SUBSET *subset){

    /*######################################################################
      Purpose:
        Read one pixel from an open observation file without advancing it.
      Input parameters:
        file, persistent observation FITS handle.
        subset, zero-based pixel coordinates.
      Input/output parameters:
        stokes, allocated profile and optional per-pixel noise buffers.
      Note:
        Missing FITS values become NaN for Profile_Prepare to reject.
        Read errors terminate the job.
    ######################################################################*/

    int status = 0, any_null = 0;
    double null_value = NAN;
    long first[4] = {1, 1, subset->coord[0]+1, subset->coord[1]+1};
    fits_movabs_hdu(file, 1, NULL, &status);
    fits_read_pix(file, TDOUBLE, first, (int)stokes->profile_count,
        &null_value, stokes->profile, &any_null, &status);
    if(status) IO_ERROR("error reading profiles: status = %d\n", status);
    if(stokes->noise_mode == NOISE_PER_PIXEL){
      fits_movabs_hdu(file, 2, NULL, &status);
      fits_read_pix(file, TDOUBLE, first, (int)stokes->profile_count,
          &null_value, stokes->noise, &any_null, &status);
      if(status) IO_ERROR("error reading per-pixel noise: status = %d\n", status);
    }
}

/*--------------------------------------------------------------------------------*/

int READ_MULTIVIEW_WAVELENGTH(STRUCT_MULTIVIEW *multiview,
    STRUCT_MPI *mpi){

    /*######################################################################
      Purpose:
        Read and validate the wavelength grids and image geometry for a set
        of co-registered observations.
      Input parameters:
        multiview, view-specific input, Stokes, parameter, and geometry 
          arrays.
        mpi, MPI communicator and rank information.
      Output parameters:
        multiview, with dimensions, solution boxes, and independently
          allocated wavelength grids initialized for every view.
      Return:
        0 on success; -1 when an individual read fails or the views do not
          share the same spatial grid and solution box.
    ######################################################################*/

    if(!multiview || !multiview->view_input || !multiview->stokes
        || multiview->nviews < 1 || !mpi) return -1;

    STRUCT_STK *stokes = multiview->stokes;

    for(int iview=0; iview<multiview->nviews; iview++){
      STRUCT_INV_IO geometry = multiview->inversion_io;
      STRUCT_INV_IO *destination = iview == 0
          ? &multiview->inversion_io : &geometry;

      if(READ_WAVELENGTH(&multiview->view_input[iview], destination,
          &stokes[iview], mpi) != 0) return -1;

      if(iview == 0) continue;

      if(geometry.nx != multiview->inversion_io.nx
          || geometry.ny != multiview->inversion_io.ny
          || memcmp(geometry.sol_box, multiview->inversion_io.sol_box,
            sizeof(geometry.sol_box)) != 0){
        if(mpi->world_rank == 0) IO_ERROR(
            "all views must use the same co-registered spatial grid and "
            "solution box.\n");
        return -1;
      }
    }
    return 0;
}

/*--------------------------------------------------------------------------------*/

void READ_MULTIVIEW_PROFILE(STRUCT_MULTIVIEW *multiview, STRUCT_SUBSET *subset){

    /*######################################################################
      Purpose:
        Read all co-registered views, then advance the pixel exactly once.
      Input/output parameters:
        multiview, initialized paths and allocated profile/noise buffers.
        subset, current coordinates, advanced only after all views are read.
    ######################################################################*/

    for(int iview=0; iview<multiview->nviews; iview++){
      if(!profile_files[iview]){
        int status = 0;
        fits_open_file(&profile_files[iview],
            multiview->view_input[iview].data_path, READONLY, &status);
        if(status) IO_ERROR("error opening view %d: status = %d\n", iview, 
            status);
      }
      READ_PROFILE(profile_files[iview], &multiview->stokes[iview], subset);
    }
    PIXEL_ADVANCE(&multiview->inversion_io, subset);
}

/*--------------------------------------------------------------------------------*/

int PIXEL_ADVANCE(STRUCT_INV_IO *input, STRUCT_SUBSET *subset){

    /*######################################################################
      Purpose:
        Advance by one profile without reading it.
      Input parameters:
        input, the input configuration.
        subset, a structure storing the pixels to read.
      Output parameters:
        subset, a structure storing the pixels to read.
      Return:
        1 when work remains; 0 after the final profile.
    ######################################################################*/

    subset->processed++;
    if(subset->processed >= input->counts){
      subset->coord[0] = input->sol_box[0][0];
      subset->coord[1] = input->sol_box[1][1]+1;
      return 0;
    } 
    if(subset->coord[0] < input->sol_box[0][1]) subset->coord[0]++;
    else{
      subset->coord[0] = input->sol_box[0][0];
      subset->coord[1]++;
    }
        
    return 1;
}

/*--------------------------------------------------------------------------------*/

static int COPY_VIEW0_METADATA(fitsfile *result, const STRUCT_MULTIVIEW *data){

    /*######################################################################
      Purpose:
        Copy view 0 observation metadata to the result image header.
      Input parameters:
        result, open result FITS positioned at the BEST_FIT HDU.
        data, view 0 observation path and inversion-region offsets.
      Output parameters:
        result, with available observation metadata added to its header.
      Return:
        0 on success; nonzero on a FITS read, write, or close failure.
      Note:
        Missing optional keywords are skipped. Observation spatial axes 3/4
        map to result axes 2/3, with CRPIX adjusted for the inversion region.
        Original dimensions are stored under OBSNAX*; result NAXIS* keywords
        retain the actual output dimensions.
    ######################################################################*/

    fitsfile *source = NULL;
    int status = 0;

    fits_open_file(&source, data->view_input[0].data_path, READONLY, &status);
    if(status) return status;

    const char *keys[] = {"DATE-OBS", "DATE-AVG", "TIMESYS", "DSUN_OBS",
        "HGLN_OBS", "HGLT_OBS", "CRLN_OBS", "CRLT_OBS", "RSUN_REF",
        "RSUN_OBS", "LONPOLE", "LATPOLE", "VPNORTH", "VPANGLE"};

    char card[FLEN_CARD];

    for(size_t i=0; i<sizeof(keys)/sizeof(*keys) && !status; i++){
      fits_read_card(source, keys[i], card, &status);
      if(status == KEY_NO_EXIST){ status = 0; continue; }
      fits_update_card(result, keys[i], card, &status);
    }

    int naxis = 0;
    long axes[4];

    fits_get_img_dim(source, &naxis, &status);
    fits_get_img_size(source, 4, axes, &status);
    fits_update_key(result, TINT, "OBSNAXIS", &naxis,
        "view 0 original image dimensionality", &status);

    for(int i=0; i<naxis && !status; i++){
      char key[16];
      snprintf(key, sizeof(key), "OBSNAX%d", i+1);
      fits_update_key(result, TLONG, key, &axes[i],
          "view 0 original axis length", &status);
    }

    const char *axis_keys[] = {"CTYPE", "CUNIT", "CRPIX", "CRVAL", "CDELT"};

    for(int axis=3; axis<=naxis && !status; axis++){
      for(int k=0; k<5 && !status; k++){
        char from[16], to[16];
        snprintf(from, sizeof(from), "%s%d", axis_keys[k], axis);
        snprintf(to, sizeof(to), "%s%d", axis_keys[k], axis-1);
        fits_read_card(source, from, card, &status);
        if(status == KEY_NO_EXIST){ status = 0; continue; }
        if(k == 2){
          double crpix;
          fits_read_key(source, TDOUBLE, from, &crpix, NULL, &status);
          crpix -= data->inversion_io.sol_box[axis-3][0];
          fits_update_key(result, TDOUBLE, to, &crpix,
              "reference pixel adjusted for inversion region", &status);
        }else{
          memset(card, ' ', 8);
          memcpy(card, to, strlen(to));
          fits_update_card(result, to, card, &status);
        }
      }

      for(int j=3; j<=naxis && !status; j++){
        char from[16], to[16];
        snprintf(from, sizeof(from), "PC%d_%d", axis, j);
        snprintf(to, sizeof(to), "PC%d_%d", axis-1, j-1);
        fits_read_card(source, from, card, &status);
        if(status == KEY_NO_EXIST){ 
          status = 0; 
          continue; 
        }
        memset(card, ' ', 8);
        memcpy(card, to, strlen(to));
        fits_update_card(result, to, card, &status);
      }
    }

    int close_status = CLOSE_FITS_FILE(&source);
    return status ? status : close_status;
}

/*--------------------------------------------------------------------------------*/

int CACHE_INIT(STRUCT_INV_IO *input, STRUCT_MPI *mpi, 
    const STRUCT_PARA *params, const STRUCT_MULTIVIEW *multiview){

    /*######################################################################
      Purpose:
        Initialize or validate the cache and result files.
      Input parameters:
        input, the input configuration.
        mpi, structure with mpi configuration.
        params, joint model layout used to label and validate result HDUs.
        multiview, resolved magnetic-field frame and observation geometry.
      Output parameters:
        input, with cache state allocated and loaded when available.
      Return:
        0 on success; fatal I/O errors terminate through IO_ERROR.
    ######################################################################*/

    const double rad_to_deg = 180.0/acos(-1.0);
    double frame_angles[3] = {multiview->target.longitude*rad_to_deg,
        multiview->target.latitude*rad_to_deg,
        multiview->target.rotation*rad_to_deg};
    const char *frame_keys[3] = {"FLDLON", "FLDLAT", "FLDROT"};
    const char *frame_comments[3] = {"field-frame longitude [deg]",
        "field-frame latitude [deg]", 
        "Counterclockwise rotation from projected solar north [deg]"};

    memcpy(input->cache_header.magic, CACHE_MAGIC,
        sizeof(input->cache_header.magic));
    input->cache_header.x_begin = input->sol_box[0][0];
    input->cache_header.x_end = input->sol_box[0][1];
    input->cache_header.y_begin = input->sol_box[1][0];
    input->cache_header.y_end = input->sol_box[1][1];
    // size of the cache matrix.
    int nxcache = input->cache_header.nx;
    int nycache = input->cache_header.ny;
    int ncache = input->cache_header.ncache;


    bool has_cache = false;
    input->cache_reused = false;
    STRUCT_CACHE *header = &(input->cache_header);
    char filename[Max_Line_Length+2];

    // CFITSIO status value MUST be initialized to zero!
    int status = 0, npar = params->nmodel+1, naxis;
    long naxes[4];

    if(mpi->world_rank==0){
      input->cache = calloc(ncache, sizeof(*input->cache));
      if(!input->cache) IO_ERROR("cannot allocate the inversion cache.\n");
      if(!input->use_cache){
        has_cache = false;
      }else{
        cache_file = fopen(input->cache_path, "rb");

        if(cache_file != NULL){
          STRUCT_CACHE disk_header = {0};
          has_cache = fread(&disk_header, sizeof(disk_header), 1, 
              cache_file) == 1;
          has_cache = has_cache
              && memcmp(disk_header.magic, CACHE_MAGIC,
                  sizeof(disk_header.magic)) == 0;

          has_cache = has_cache && nxcache == disk_header.nx 
              && nycache == disk_header.ny && ncache == disk_header.ncache 
              && disk_header.x_begin == header->x_begin 
              && disk_header.x_end == header->x_end 
              && disk_header.y_begin == header->y_begin 
              && disk_header.y_end == header->y_end;
          if(has_cache){
            
            has_cache = fread(input->cache, sizeof(int), 
                (size_t)ncache, cache_file) == (size_t)ncache;
            if(has_cache){
              input->cache_reused = true;
              IO_VERBOSE(2, "\n *** cache file read. ***\n");
            }

          }
          if(!has_cache){
            IO_VERBOSE(2, "\n ** %s is not a correct cache file.", 
                input->cache_path);     
          }
          if(CLOSE_STD_FILE(&cache_file) != 0){
            IO_ERROR("cannot close cache file after reading.\n");
          }
        }
      }

      if(!has_cache){
        memcpy(header->magic, CACHE_MAGIC, sizeof(header->magic));
        header->nx = nxcache;
        header->ny = nycache;
        header->ncache = ncache;
        memset(input->cache, 0, (size_t)ncache*sizeof(*input->cache));
        if(input->use_cache){
          IO_VERBOSE(2, "\n  *** no correct cache file found. ***");     
          IO_VERBOSE(2, "\n   ** creating a cache file.");  

          cache_file = fopen(input->cache_path, "wb");
          if(!cache_file) IO_ERROR("cannot create cache file.\n");
          if(fwrite(header, sizeof(*header), 1, cache_file) != 1 
              || fwrite(input->cache, sizeof(int), (size_t)ncache, 
              cache_file) != (size_t)ncache){
            IO_ERROR("cannot initialize cache file.\n");
          }
          if(CLOSE_STD_FILE(&cache_file) != 0){
            IO_ERROR("cannot flush and close the initialized cache file.\n");
          }
        }

        IO_VERBOSE(2, "\n   ** creating a fits file for the result.");

        snprintf(filename, sizeof(filename), "!%s", 
            input->result_path);
        fits_create_file(&res_file, filename, &status);
        if(status) IO_ERROR("error creating the result file: " 
            "status = %d \n", status);   

        naxis = 3;
        naxes[0] = npar;
        naxes[1] = nxcache;
        naxes[2] = nycache;

        fits_create_img(res_file, FLOAT_IMG, naxis, naxes, &status);
        if(status) IO_ERROR("error creating the image HDU: " 
            "status = %d \n", status);    

        fits_update_key(res_file, TSTRING, "EXTNAME", "BEST_FIT", 
            "model parameters and log likelihood", &status);

        if(!status) status = COPY_VIEW0_METADATA(res_file, multiview);

        for(int i=0; i<3; i++){
          fits_update_key(res_file, TDOUBLE, frame_keys[i], &frame_angles[i],
              frame_comments[i], &status);
        }

        int nmodel = params->nmodel;
        int nlines = params->nlines;
        int nregions = params->nregions;
        int nviews = params->nviews > 0 ? params->nviews : 1;
        fits_update_key(res_file, TINT, "NMODEL", &nmodel, 
            "number of model parameters", &status);
        fits_update_key(res_file, TINT, "NLINES", &nlines, 
            "number of spectral lines", &status);
        fits_update_key(res_file, TINT, "NREGION", &nregions, 
            "number of spectral regions", &status);
        fits_update_key(res_file, TINT, "NVIEWS", &nviews,
            "number of jointly inverted views", &status);
        fits_update_key(res_file, TINT, "XBEGIN", &input->sol_box[0][0],
            "original-image x offset", &status);
        fits_update_key(res_file, TINT, "YBEGIN", &input->sol_box[1][0],
            "original-image y offset", &status);
        for(int imodel=0; imodel<params->nmodel; imodel++){
          char key[9], name[64];
          MODEL_PARAMETER_KEY(imodel, key);
          MODEL_PARAMETER_NAME(params, imodel, name, sizeof(name));
          fits_update_key(res_file, TSTRING, key, name, 
              "model parameter name", &status);
        }

        long error_axes[4] = {2, params->nmodel, nxcache, nycache};
        fits_create_img(res_file, FLOAT_IMG, 4, error_axes, &status);
        fits_update_key(res_file, TSTRING, "EXTNAME", "PARAMETER_QUANTILE",
            "marginal 15.87 and 84.13 percent quantiles", &status);
        fits_update_key(res_file, TSTRING, "QTYPE", "MARGINAL",
            "axis 1 stores lower and upper parameter quantiles", &status);

        long diagnostic_axes[3] = {3, nxcache, nycache};
        fits_create_img(res_file, FLOAT_IMG, 3, diagnostic_axes, &status);
        fits_update_key(res_file, TSTRING, "EXTNAME", "SAMPLING_DIAGNOSTICS",
            "per-pixel sampling diagnostics", &status);
        fits_update_key(res_file, TSTRING, "DIAG000", "burnin_acceptance",
            "accepted/proposed, fraction from 0 to 1", &status);
        fits_update_key(res_file, TSTRING, "DIAG001", "sampling_acceptance",
            "accepted/proposed, fraction from 0 to 1", &status);
        fits_update_key(res_file, TSTRING, "DIAG002", "burnin_generations",
            "actual proposal generations, excluding initial state", &status);

        int fits_status = status;
        int close_status = CLOSE_FITS_FILE(&res_file);
        if(fits_status) IO_ERROR("error creating result FITS metadata or "
            "parameter-quantile HDU: status = %d.\n", fits_status);
        if(close_status) IO_ERROR("error in closing the result file.\n");

      }else{

        IO_VERBOSE(2, "\n   ** opening the corresponding "
            "result files.");
        
        fits_open_file(&res_file, input->result_path, 
            READWRITE, &status);
 
        if(status) IO_ERROR("error in opening the result file: " 
            "status = %d \n",status);

        for(int i=0; i<3; i++){
          double disk_angle;
          fits_read_key(res_file, TDOUBLE, frame_keys[i], &disk_angle,
              NULL, &status);
          if(status || !isfinite(disk_angle)
              || fabs(disk_angle-frame_angles[i]) > 1e-10){
            IO_ERROR("result field frame is missing or differs from input; "
                "regenerate result and cache files.\n");
          }
        }

        // get the dimension of the data hdu
        fits_get_img_dim(res_file, &naxis, &status);
        if(status) IO_ERROR("error in getting dimension of the"
            " result file: status = %d \n", status);   
        if(naxis!=3) IO_ERROR( "error in the dimension of the"
            " result file: status = %d \n", status);   
        // get the size of each dimension 
        fits_get_img_size(res_file, naxis, naxes, &status);
        if(status) IO_ERROR("error in getting size of the"
            " result file: status = %d \n", status);   

        if(naxes[0]!=npar || naxes[1]!=nxcache || naxes[2]!=nycache){
          IO_ERROR("wrong size of the result file: status = %d \n", 
              status);   
        } 

        char extname[FLEN_VALUE] = "";
        int disk_nmodel = 0, disk_nlines = 0, disk_nregions = 0;
        int disk_nviews = 0;
        fits_read_key(res_file, TSTRING, "EXTNAME", extname, NULL, &status);
        fits_read_key(res_file, TINT, "NMODEL", &disk_nmodel, NULL, &status);
        fits_read_key(res_file, TINT, "NLINES", &disk_nlines, NULL, &status);
        fits_read_key(res_file, TINT, "NREGION", &disk_nregions, NULL, &status);
        fits_read_key(res_file, TINT, "NVIEWS", &disk_nviews, NULL, &status);
        if(status || strcmp(extname, "BEST_FIT") != 0
            || disk_nmodel != params->nmodel || disk_nlines != params->nlines
            || disk_nregions != params->nregions
            || disk_nviews != (params->nviews > 0 ? params->nviews : 1)){
          IO_ERROR("result FITS metadata does not match this inversion.\n");
        }
        for(int imodel=0; imodel<params->nmodel; imodel++){
          char key[9], disk_name[FLEN_VALUE] = "", expected_name[64];
          MODEL_PARAMETER_KEY(imodel, key);
          MODEL_PARAMETER_NAME(params, imodel, expected_name,
              sizeof(expected_name));
          fits_read_key(res_file, TSTRING, key, disk_name, NULL, &status);
          if(status || strcmp(disk_name, expected_name) != 0){
            IO_ERROR("result FITS parameter metadata is inconsistent.\n");
          }
        }

        int nhdus = 0;
        fits_get_num_hdus(res_file, &nhdus, &status);
        if(status || nhdus < 2) IO_ERROR(
            "result file does not contain the parameter-quantile HDU.\n");
        fits_movabs_hdu(res_file, 2, NULL, &status);
        fits_get_img_dim(res_file, &naxis, &status);
        fits_get_img_size(res_file, 4, naxes, &status);
        extname[0] = '\0';
        fits_read_key(res_file, TSTRING, "EXTNAME", extname, NULL, &status);
        if(status || naxis != 4 || naxes[0] != 2 
            || naxes[1] != params->nmodel 
            || naxes[2] != nxcache || naxes[3] != nycache
            || strcmp(extname, "PARAMETER_QUANTILE") != 0){
          IO_ERROR("wrong size or type of the parameter-quantile HDU.\n");
        }
        fits_movabs_hdu(res_file, 3, NULL, &status);
        fits_get_img_dim(res_file, &naxis, &status);
        fits_get_img_size(res_file, 3, naxes, &status);
        fits_read_key(res_file, TSTRING, "EXTNAME", extname, NULL, &status);
        if(status || naxis != 3 || naxes[0] != 3
            || naxes[1] != nxcache || naxes[2] != nycache
            || strcmp(extname, "SAMPLING_DIAGNOSTICS") != 0){
          IO_ERROR("result requires a matching SAMPLING_DIAGNOSTICS HDU; "
              "regenerate result and cache files.\n");
        }
        status = CLOSE_FITS_FILE(&res_file);
        if(status) IO_ERROR("error in closing the result file.\n");

      }

      fits_open_file(&res_file, input->result_path, READWRITE, &status);
      if(status) IO_ERROR("cannot keep result FITS open: status = %d\n", status);
      if(input->use_cache){
        cache_file = fopen(input->cache_path, "r+b");
        if(!cache_file) IO_ERROR("cannot open cache for updates.\n");
      }
    }

    int cache_reused = input->cache_reused ? 1 : 0;
    MPI_REQUIRE_SUCCESS(MPI_Bcast(&cache_reused, 1, MPI_INT, 0,
        MPI_COMM_WORLD), "broadcast cache reuse status");
    input->cache_reused = cache_reused != 0;

    return 0;
}

/*--------------------------------------------------------------------------------*/

void WRITE_RESULT(STRUCT_INV_IO *input, const STRUCT_SUBSET *subset,
    bool mark_complete){

    /*######################################################################
      Purpose:
        Write inversion results and optionally mark the subset as cached.
      Input parameters:
        input, the input configuration.
        subset, result pixel coordinates.
        mark_complete, whether to mark the cache entry as successfully
          completed.
      Output parameters:
        input, whose result buffer is written to disk.
    ######################################################################*/

    if(subset->coord[0] < input->sol_box[0][0]
        || subset->coord[0] > input->sol_box[0][1]
        || subset->coord[1] < input->sol_box[1][0]
        || subset->coord[1] > input->sol_box[1][1]){
      IO_ERROR("result pixel lies outside sol_box.\n");
    }

    int status = 0;
    long fpixel[4] = {1, 1, 1, 1};

    fpixel[0] = 1;
    fpixel[1] = subset->coord[0]+1-input->sol_box[0][0];
    fpixel[2] = subset->coord[1]+1-input->sol_box[1][0];

    fits_movabs_hdu(res_file, 1, NULL, &status);
    fits_write_pix(res_file, TDOUBLE, fpixel, input->result_nparams+1, 
          input->result_buffer, &status);
    if(status) IO_ERROR("error in writing the result file: " 
        "status = %d \n", status);  

    long error_pixel[4] = {1, 1, fpixel[1], fpixel[2]};
    fits_movabs_hdu(res_file, 2, NULL, &status);
    fits_write_pix(res_file, TDOUBLE, error_pixel,
        input->result_nparams*2, input->error_buffer, &status);
    if(status) IO_ERROR("error writing the parameter quantiles: "
        "status = %d \n", status);

    fits_movabs_hdu(res_file, 3, NULL, &status);
    fits_write_pix(res_file, TDOUBLE, fpixel, 3,
        input->diagnostics_buffer, &status);
    if(status) IO_ERROR("error writing sampling diagnostics: status = %d\n", 
        status);

    // Commit the result before marking its cache entry complete.
    fits_flush_file(res_file, &status);
    if(status) IO_ERROR("error flushing result FITS: status = %d\n", status);

    if(input->use_cache && mark_complete){
      long offset = (long)sizeof(input->cache_header) 
          +(long)((subset->coord[1]-input->sol_box[1][0]) 
          *input->cache_header.nx 
          +(subset->coord[0]-input->sol_box[0][0]))*(long)sizeof(int);
      int one = 1;

      if(fseek(cache_file, offset, SEEK_SET) != 0){
        IO_ERROR("cannot update cache file.\n");
      }

      if(fwrite(&one, sizeof(int), 1, cache_file) != 1){
        IO_ERROR("cannot write cache entry.\n");
      }
    
      if(fflush(cache_file) != 0){
        IO_ERROR("cannot flush the updated cache file.\n");
      }
    }
}

/*--------------------------------------------------------------------------------*/

int CLOSE_FILES(void){

    /*######################################################################
      Purpose:
        Close all files owned by the I/O and logging modules.
      Input parameters:
        None.
      Return:
        Number of cache, FITS, and log files that failed to close.
    ######################################################################*/

    int status = 0;
    if(CLOSE_STD_FILE(&cache_file) != 0){
      LOG_ERROR(ERR_LVL_WARNING, "CLOSE_FILES", "Error closing cache file.");
      status++;
    }
    if(CLOSE_FITS_FILE(&obs_file)!=0) status++;
    for(int iview=0; iview<MAX_VIEWS; iview++)
      if(CLOSE_FITS_FILE(&profile_files[iview]) != 0) status++;

    if(CLOSE_FITS_FILE(&res_file)!=0) status++;

    if(LOG_FINALIZE() != 0){
      LOG_WRITE("-WARNING in routine CLOSE_FILES: Error closing log file.",
          true, true);
      status++;
    }

    return status;
}

/*--------------------------------------------------------------------------------*/
