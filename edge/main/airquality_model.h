#ifndef AIRQUALITY_MODEL_H
#define AIRQUALITY_MODEL_H

#include <stdint.h>

#define AQ_INPUT_SIZE 4
#define AQ_HIDDEN1_SIZE 32
#define AQ_HIDDEN2_SIZE 16
#define AQ_OUTPUT_SIZE 3

extern const int8_t aq_weights_0[128];
extern const int32_t aq_biases_0[32];
extern const float aq_weight_scales_0[32];
extern const int8_t aq_weights_1[512];
extern const int32_t aq_biases_1[16];
extern const float aq_weight_scales_1[16];
extern const int8_t aq_weights_2[48];
extern const int32_t aq_biases_2[3];
extern const float aq_weight_scales_2[3];

extern const float aq_scaler_mean[4];
extern const float aq_scaler_scale[4];

extern const float aq_input_scale[1];
extern const float aq_activation_scales[2];

#endif
