
#include "airquality_inference.h"
#include "airquality_model.h"

#include <math.h>
#include <stddef.h>

/* Architecture */
#define INPUT_SIZE 4
#define HIDDEN1 32
#define HIDDEN2 16
#define OUTPUT_SIZE 3

/* Quantization helpers */

static int8_t quantize_int8(float value, float scale)
{
    long q = lrintf(value / scale);

    if (q > 127)
        q = 127;
    if (q < -127)
        q = -127;

    return (int8_t)q;
}

/* Potentiometer -> simulated CO2 */

float aq_simulate_co2(uint16_t adc)
{
    if (adc > 4095)
    {
        adc = 4095;
    }

    return 252.0f + ((float)adc / 4095.0f) * 2262.0f;
}

/* Input standardization */

static void standardize(
    const float raw[4],
    float scaled[4])
{
    for (int i = 0; i < 4; i++)
    {
        scaled[i] =
            (raw[i] - aq_scaler_mean[i]) / aq_scaler_scale[i];
    }
}

/* Layer 1: 4 -> 32 */

static void inference_layer1(
    const int8_t input[INPUT_SIZE],
    int8_t output[HIDDEN1])
{
    const float input_scale = aq_input_scale[0];

    for (int j = 0; j < HIDDEN1; j++)
    {

        int32_t accumulator = aq_biases_0[j];

        for (int i = 0; i < INPUT_SIZE; i++)
        {

            int32_t weight =
                aq_weights_0[i * HIDDEN1 + j];

            accumulator +=
                (int32_t)input[i] * weight;
        }

        float real_value =
            (float)accumulator * input_scale * aq_weight_scales_0[j];

        float activated = tanhf(real_value);

        output[j] = quantize_int8(
            activated,
            aq_activation_scales[0]);
    }
}

/* Layer 2: 32 -> 16 */

static void inference_layer2(
    const int8_t input[HIDDEN1],
    int8_t output[HIDDEN2])
{
    const float input_scale =
        aq_activation_scales[0];

    for (int j = 0; j < HIDDEN2; j++)
    {

        int32_t accumulator = aq_biases_1[j];

        for (int i = 0; i < HIDDEN1; i++)
        {

            int32_t weight =
                aq_weights_1[i * HIDDEN2 + j];

            accumulator +=
                (int32_t)input[i] * weight;
        }

        float real_value =
            (float)accumulator * input_scale * aq_weight_scales_1[j];

        float activated = tanhf(real_value);

        output[j] = quantize_int8(
            activated,
            aq_activation_scales[1]);
    }
}

/* Layer 3: 16 -> 3 */

static AQClass inference_output(
    const int8_t input[HIDDEN2])
{
    const float input_scale =
        aq_activation_scales[1];

    float logits[OUTPUT_SIZE];

    for (int j = 0; j < OUTPUT_SIZE; j++)
    {

        int32_t accumulator = aq_biases_2[j];

        for (int i = 0; i < HIDDEN2; i++)
        {

            int32_t weight =
                aq_weights_2[i * OUTPUT_SIZE + j];

            accumulator +=
                (int32_t)input[i] * weight;
        }

        logits[j] =
            (float)accumulator * input_scale * aq_weight_scales_2[j];
    }

    /* Argmax: Softmax is unnecessary for class selection */

    int best_index = 0;

    for (int i = 1; i < OUTPUT_SIZE; i++)
    {
        if (logits[i] > logits[best_index])
        {
            best_index = i;
        }
    }

    return (AQClass)best_index;
}

/* Main inference function */

AQClass aq_predict_scaled(const float features[4])
{
    int8_t input_q[INPUT_SIZE];
    int8_t hidden1[HIDDEN1];
    int8_t hidden2[HIDDEN2];

    /* Quantize standardized input */

    for (int i = 0; i < INPUT_SIZE; i++)
    {
        input_q[i] = quantize_int8(
            features[i],
            aq_input_scale[0]);
    }

    inference_layer1(input_q, hidden1);
    inference_layer2(hidden1, hidden2);

    return inference_output(hidden2);
}

/* Raw sensor input -> preprocessing -> inference */

AQClass aq_predict_raw(const AQRawInput *input)
{
    if (input == NULL)
    {
        return AQ_CLASS_MOYEN;
    }

    float raw[4] = {
        input->temperature,
        input->humidity,
        input->light,
        aq_simulate_co2(input->potentiometer)};

    float scaled[4];

    standardize(raw, scaled);

    return aq_predict_scaled(scaled);
}

/* Classification name */

const char *aq_class_name(AQClass classification)
{
    switch (classification)
    {

    case AQ_CLASS_BON:
        return "BON";

    case AQ_CLASS_MAUVAIS:
        return "MAUVAIS";

    case AQ_CLASS_MOYEN:
        return "MOYEN";

    default:
        return "UNKNOWN";
    }
}
