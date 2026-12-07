#pragma once

/*--------------------------------------------------------------------------------*/

#include "me_solver.h"

/*--------------------------------------------------------------------------------*/

extern int Observation_Angle_Set(STRUCT_VIEW_GEOMETRY *angle,
    double longitude, double latitude, double stokes_rotation);

extern int Target_Position_Set(STRUCT_TARGET_POSITION *target,
    double longitude, double latitude, double rotation, bool use_view0);

extern void Frame_Basis_Set(double longitude, double latitude, double rotation,
    double z[3], double x[3], double y[3]);

extern void Field_Transform_Init(STRUCT_STK *stokes);

extern void Target_Field_Transform(const double target_field[3],
    const STRUCT_STK *stokes, double local_field[3]);

/*--------------------------------------------------------------------------------*/
