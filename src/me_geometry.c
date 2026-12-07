
#include "me_geometry.h"
#include <math.h>

/*--------------------------------------------------------------------------------*/

static const double L_Pi = 3.14159265358979323846;

/*--------------------------------------------------------------------------------*/

int Observation_Angle_Set(STRUCT_VIEW_GEOMETRY *angle, double longitude, 
    double latitude, double stokes_rotation){

    /*######################################################################
      Purpose:
        Store and normalize an observer position and Stokes reference angle
          in the Sun-centered equatorial coordinate system.
      Input parameters:
        longitude, heliographic observer longitude in radians.
        latitude, heliographic observer latitude in radians.
        stokes_rotation, rotation in radians from projected solar north 
          toward local +y about the Sun-to-observer line of sight.
      Output parameters:
        angle, populated observation-angle structure. Longitude is mapped
        to [-pi, pi], and rotation is mapped to [0, pi).
      Return:
        0 on success; -1 for latitude outside [-pi/2, pi/2].
    ######################################################################*/
    
    if(latitude < -0.5*L_Pi || latitude > 0.5*L_Pi) return -1;

    angle->longitude = remainder(longitude, 2.0*L_Pi);
    angle->latitude = latitude;
    angle->stokes_rotation = fmod(stokes_rotation, L_Pi);

    if(angle->stokes_rotation < 0.0) angle->stokes_rotation += L_Pi;

    return 0;
}

/*--------------------------------------------------------------------------------*/

int Target_Position_Set(STRUCT_TARGET_POSITION *target, double longitude,
    double latitude, double rotation, bool use_view0){

    /*######################################################################
      Purpose:
        Store and normalize the complete shared field-frame configuration.
      Input parameters:
        longitude, heliographic target longitude in radians.
        latitude, heliographic target latitude in radians.
        rotation, field-frame rotation in radians, normalized to [0, 2*pi).
        use_view0, copy view 0 axes instead of constructing an explicit frame.
      Output parameters:
        target, populated target-position structure.  Longitude is mapped to
        the interval [-pi, pi].
      Return:
        0 on success; -1 for latitude outside [-pi/2, pi/2].
    ######################################################################*/

    if(latitude < -0.5*L_Pi || latitude > 0.5*L_Pi) return -1;

    target->longitude = remainder(longitude, 2.0*L_Pi);
    target->latitude = latitude;
    target->rotation = fmod(rotation, 2.0*L_Pi);

    if(target->rotation < 0.0) target->rotation += 2.0*L_Pi;

    target->use_view0 = use_view0;

    return 0;
}

/*--------------------------------------------------------------------------------*/

void Frame_Basis_Set(double longitude, double latitude, double rotation,
    double z[3], double x[3], double y[3]){

    /*######################################################################
      Purpose:
        Construct rotated right-handed axes using the longitude meridian.
      Input parameters:
        longitude, latitude, rotation, normalized angles in radians.
      Output parameters:
        z, x, y, basis vectors in the common solar frame.
      Note:
        At a pole, longitude selects the limiting northward direction.
        BX = x[0]*Bx+y[0]*By+z[0]*Bz
        BY = x[1]*Bx+y[1]*By+z[1]*Bz
        BZ = x[2]*Bx+y[2]*By+z[2]*Bz
    ######################################################################*/

    const double sin_lon = sin(longitude), cos_lon = cos(longitude);
    const double sin_lat = sin(latitude), cos_lat = cos(latitude);
    const double s = sin(rotation), c = cos(rotation);

    x[0] = -c*sin_lat*cos_lon+s*sin_lon;
    x[1] = -c*sin_lat*sin_lon-s*cos_lon;
    x[2] = c*cos_lat;

    y[0] = s*sin_lat*cos_lon+c*sin_lon;
    y[1] = s*sin_lat*sin_lon-c*cos_lon;
    y[2] = -s*cos_lat;

    z[0] = cos_lat*cos_lon;
    z[1] = cos_lat*sin_lon;
    z[2] = sin_lat;
}

/*--------------------------------------------------------------------------------*/

void Field_Transform_Init(STRUCT_STK *stokes){

    /*######################################################################
      Purpose:
        Precompute the field-frame to observer-frame transformation matrix.
      Input/output parameters:
        stokes, initialized bases and the receiving field_transform matrix.
      Note:
        Rows and columns are ordered {Bz, Bx, By}.
    ######################################################################*/

    const STRUCT_TARGET_BASIS *basis = stokes->target_basis;
    const double *target[3] = {basis->target_z, basis->target_x, 
        basis->target_y};
    const double *observer[3] = {stokes->view_z, stokes->view_x, 
        stokes->view_y};

    for(int i=0; i<3; i++){
      for(int j=0; j<3; j++){
        stokes->field_transform[i][j] = observer[i][0]*target[j][0]
            +observer[i][1]*target[j][1]+observer[i][2]*target[j][2];
      }
    }
}

/*--------------------------------------------------------------------------------*/

void Target_Field_Transform(const double target_field[3], 
    const STRUCT_STK *stokes, double local_field[3]){

    /*######################################################################
      Purpose:
        Transform field-frame {Bz, Bx, By} to observer's frame.
      Input parameters:
        target_field, field in the radial, northward, transverse basis.
        stokes, workspace with the precomputed field_transform matrix.
      Output parameters:
        local_field, observer-frame {Bz, Bx, By}.
    ######################################################################*/

    const double bz = target_field[0]; 
    const double bx = target_field[1]; 
    const double by = target_field[2];

    for(int i=0; i<3; i++){
      local_field[i] = stokes->field_transform[i][0]*bz
          +stokes->field_transform[i][1]*bx+stokes->field_transform[i][2]*by;
    }
}

/*--------------------------------------------------------------------------------*/
