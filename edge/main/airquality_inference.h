
#ifndef AIRQUALITY_INFERENCE_H
#define AIRQUALITY_INFERENCE_H

#include <stdint.h>

typedef enum
{
    AQ_CLASS_BON = 0,
    AQ_CLASS_MAUVAIS = 1,
    AQ_CLASS_MOYEN = 2
} AQClass;

typedef struct
{
    float temperature;
    float humidity;
    float light;
    uint16_t potentiometer;
} AQRawInput;

/*
 * Convert potentiometer ADC (0-4095)
 * to simulated CO2 (252-2514).
 */
float aq_simulate_co2(uint16_t adc);

/*
 * Run inference using raw sensor values.
 * Returns class index: 0, 1, or 2.
 */
AQClass aq_predict_raw(const AQRawInput *input);

/*
 * Run inference using already standardized features.
 */
AQClass aq_predict_scaled(const float features[4]);

const char *aq_class_name(AQClass classification);

#endif
