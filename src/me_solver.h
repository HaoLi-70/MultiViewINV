
#pragma once

/*--------------------------------------------------------------------------------*/

#include <stdbool.h>
#include <stddef.h>
#include "faddeeva.h"
#include "input_reader.h"

/*--------------------------------------------------------------------------------*/

typedef enum Model_Parameter_Kind{
    PARAM_B0,
    PARAM_B1,
    PARAM_B2,
    PARAM_VLOS,
    PARAM_DOPPLER,
    PARAM_DAMPING,
    PARAM_ETA,
    PARAM_CONTINUUM,
    PARAM_BETA
}MODEL_PARAMETER_KIND;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_SpectralRegion{

    int iw_begin, iw_end;
    int continuum_index, beta_index;
    double custom_limits[2][2], custom_value[2];
    bool custom_bounds[2], custom_inversion[2], custom_inv[2];

}STRUCT_REGION;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_MEline{

    // center of the wavelength, effective lande factor, a precomputed 
    // coeffcient related to the Zeeman splitting.
    double wavelength0, lande_factor, zeeman_shift;
    int iw_begin, iw_end;
    int dopp_index, damp_index, eta_index;
    double custom_limits[3][2], custom_value[3];
    bool custom_bounds[3], custom_inversion[3], custom_inv[3];

}STRUCT_MELINE;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Parameter{

    STRUCT_MELINE *lines;
    STRUCT_REGION *regions;
    
    int nlines, nregions, nmodel;

    double limits[MAX_MODEL_PARAMS][2];
    double initial_vlos_bounds[2];
    bool initial_vlos_valid;

    bool inv[MAX_MODEL_PARAMS];
    double value_const[MAX_MODEL_PARAMS];
    MODEL_PARAMETER_KIND kind[MAX_MODEL_PARAMS];
    int *free_index;
    int bx_free_index, by_free_index;
    // number of free parameter.
    int npar;

    double **bounds;
    double *proposal_scale;
    bool *narrower_guess;

    int nviews;
    int model_view[MAX_MODEL_PARAMS];
    int model_local[MAX_MODEL_PARAMS];
    const struct Struct_Parameter *view_params;

}STRUCT_PARA;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_TargetBasis{

    double target_z[3], target_x[3], target_y[3];

}STRUCT_TARGET_BASIS;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_Stokes{

    int nw;
    size_t profile_count;

    double *wavelength, *profile, *synthetic, *inv_noise;

    // Absolute wavelength gap [Angstrom] used to split spectral regions.
    double region_gap;
    double line_wing_widths;
    NOISE_MODE noise_mode;
    double noise_level[4];
    double *noise;
    bool global_noise_ready;

    STRUCT_FADDEEVA faddeeva;

    STRUCT_TARGET_BASIS *target_basis;

    double view_z[3], view_x[3], view_y[3];
    double field_transform[3][3];

}STRUCT_STK;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_ViewGeometry{

    double longitude, latitude, stokes_rotation;

}STRUCT_VIEW_GEOMETRY;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_TargetPosition{

    double longitude, latitude, rotation;
    bool use_view0;

}STRUCT_TARGET_POSITION;

/*--------------------------------------------------------------------------------*/

typedef struct Struct_MEView{

    STRUCT_STK *stokes;
    const STRUCT_PARA *params;

    STRUCT_VIEW_GEOMETRY observation_angle;

}STRUCT_ME_VIEW;

/*--------------------------------------------------------------------------------*/

extern void Milne_Eddington(const double target_field[3],
    const double *model_values, STRUCT_STK *stokes, const STRUCT_PARA *params);

extern int Profile_Prepare(STRUCT_STK *stokes, STRUCT_PARA *params);

extern int Spectral_Lines_Init(STRUCT_STK *stokes, STRUCT_PARA *params);

/*--------------------------------------------------------------------------------*/
