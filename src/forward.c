#include "forward.h"
#include "logger.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/*--------------------------------------------------------------------------------*/

    /*######################################################################
      Module:
        Single-process synthesis of per-view fitted Stokes profiles from
        the stored joint inversion result.
    ######################################################################*/

/*--------------------------------------------------------------------------------*/

static int validate_result(fitsfile *result, const STRUCT_MULTIVIEW *data){

    /*######################################################################
      Purpose:
        Verify that the result image and parameter names match the current
        joint model and selected pixel box.
      Input parameters:
        result, open result FITS positioned at its BEST_FIT primary HDU.
        data, initialized multi-view layout and selected image region.
      Return:
        0 when the stored layout matches; -1 for missing or mismatched
        metadata.
    ######################################################################*/

    const STRUCT_INV_IO *input = &data->inversion_io;
    const STRUCT_PARA *joint = &data->joint_params;
    int status = 0, naxis = 0, nmodel = 0, nviews = 0;
    long axes[3] = {0};
    char extname[FLEN_VALUE] = "";

    fits_get_img_dim(result, &naxis, &status);
    fits_get_img_size(result, 3, axes, &status);
    fits_read_key(result, TSTRING, "EXTNAME", extname, NULL, &status);
    fits_read_key(result, TINT, "NMODEL", &nmodel, NULL, &status);
    fits_read_key(result, TINT, "NVIEWS", &nviews, NULL, &status);

    if(status || naxis != 3 || axes[0] != joint->nmodel+1
        || axes[1] != input->cache_header.nx
        || axes[2] != input->cache_header.ny
        || nmodel != joint->nmodel || nviews != data->nviews
        || strcmp(extname, "BEST_FIT") != 0){ 
      return -1;
    }

    int xbegin = 0, ybegin = 0;
    fits_read_key(result, TINT, "XBEGIN", &xbegin, NULL, &status);
    fits_read_key(result, TINT, "YBEGIN", &ybegin, NULL, &status);
    
    if(status || xbegin != input->sol_box[0][0]
        || ybegin != input->sol_box[1][0]) return -1;

    for(int i=0; i<joint->nmodel; i++){
      char key[16], name[64], actual[FLEN_VALUE] = "";
      snprintf(key, sizeof(key), "PAR%03d", i);
      MODEL_PARAMETER_NAME(joint, i, name, sizeof(name));
      fits_read_key(result, TSTRING, key, actual, NULL, &status);
      if(status || strcmp(name, actual) != 0) return -1;
    }

    return 0;
}

/*--------------------------------------------------------------------------------*/

int FORWARD_RUN(STRUCT_MULTIVIEW *data){

    /*######################################################################
      Purpose:
        Read best-fit joint parameters and synthesize the Stokes profiles
        for every configured view and selected spatial pixel.
      Input parameters:
        data, initialized model offsets, view workspaces, wavelength grids,
          result path, and synthetic output prefix.
      Output parameters:
        data, whose synthetic workspaces are reused per pixel;
          one FITS file per view is created on disk.
      Return:
        0 after all eligible pixels are written; -1 for invalid metadata,
        or I/O failure.
    ######################################################################*/

    STRUCT_INV_IO *input = &data->inversion_io;
    const STRUCT_PARA *joint = &data->joint_params;
    fitsfile *result = NULL;
    fitsfile *output[MAX_VIEWS] = {0};
    char path[Max_Line_Length+32];
    int status = 0, failed = 0, generated = 0;
    double local[MAX_VIEW_MODEL_PARAMS];
    long result_pixel[3] = {1, 1, 1};

    fits_open_file(&result, input->result_path, READONLY, &status);
    if(status || validate_result(result, data) != 0){
      LOG_ERROR(ERR_LVL_ERROR, "FORWARD_RUN",
          "result FITS is missing or its model layout does not match.\n");
      failed = 1;
      goto done;
    }

    for(int view=0; view<data->nviews; view++){
      snprintf(path, sizeof(path),
          "!%s_view%d.fits", input->synthetic_path, view);

      STRUCT_STK *stokes = &data->stokes[view];
      long axes[4] = {stokes->nw, 4, input->cache_header.nx,
          input->cache_header.ny};

      fits_create_file(&output[view], path, &status);
      fits_create_img(output[view], DOUBLE_IMG, 4, axes, &status);
      fits_update_key(output[view], TSTRING, "EXTNAME", "SYNTHETIC",
          "fitted Stokes I,Q,U,V", &status);

      fits_update_key(output[view], TINT, "VIEW", &view,
          "zero-based observation view", &status);

      fits_update_key(output[view], TINT, "XBEGIN", &input->sol_box[0][0],
          "original-image x offset", &status);

      fits_update_key(output[view], TINT, "YBEGIN", &input->sol_box[1][0],
          "original-image y offset", &status);

      if(status){
        LOG_ERROR(ERR_LVL_ERROR, "FORWARD_RUN",
            "failed to create a synthetic FITS file.\n");
        failed = 1;
        goto done;
      }
    }

    for(int y=1; y<=input->cache_header.ny; y++){
      for(int x=1; x<=input->cache_header.nx; x++){
        result_pixel[1] = x;
        result_pixel[2] = y;

        fits_read_pix(result, TDOUBLE, result_pixel, joint->nmodel+1,
            NULL, input->result_buffer, NULL, &status);

        if(status){ 
          failed = 1; 
          goto done; 
        }

        int valid = isfinite(input->result_buffer[joint->nmodel]);
        int all_zero = valid;

        for(int i=0; i<joint->nmodel; i++){
          if(!isfinite(input->result_buffer[i])) valid = 0;
          if(input->result_buffer[i] != 0.0) all_zero = 0;
        }

        if(all_zero && input->result_buffer[joint->nmodel] == 0.0){
          valid = 0;
        }
        if(!valid) continue;

        for(int view=0; view<data->nviews; view++){
          STRUCT_STK *stokes = &data->stokes[view];
          const STRUCT_PARA *params = &data->view_params[view];
          
          memcpy(local+3, input->result_buffer+data->model_offset[view],
              (size_t)(params->nmodel-3)*sizeof(*local));

          Milne_Eddington(input->result_buffer, local,
              data->views[view].stokes, data->views[view].params);

          long first[4] = {1,1,result_pixel[1],result_pixel[2]};
          fits_write_pix(output[view], TDOUBLE, first, 
              (int)stokes->profile_count, stokes->synthetic, &status);
          if(status){ failed = 1; goto done; }
        }
        generated++;
      }
    }

done:
    if(!failed){
      snprintf(message_buffer, sizeof(message_buffer),
          "Forward synthesis completed for %d pixels and %d views.",
          generated, data->nviews);
      LOG_WRITE(message_buffer, true, true);
      if(LOG_FLUSH() != 0) LOG_ERROR(ERR_LVL_WARNING, "FORWARD_RUN",
          "Failed to flush completion log.");
    }

    if(CLOSE_FITS_FILE(&result) != 0) failed = 1;
    for(int view=0; view<data->nviews; view++)
      if(CLOSE_FITS_FILE(&output[view]) != 0) failed = 1;

    if(failed) LOG_ERROR(ERR_LVL_ERROR, "FORWARD_RUN",
      "forward synthesis failed; output files may be incomplete.\n");

    return failed ? -1 : 0;
}

/*--------------------------------------------------------------------------------*/
