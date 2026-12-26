
#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>
#include <math.h>
#include "airquality_test.h"
#include "airquality_inference.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include "driver/gpio.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_log.h"
#include "esp_rom_sys.h"

#include <string.h>

#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "mqtt_client.h"
#include "freertos/event_groups.h"
#include "nvs_flash.h"
#include "mqtt_client.h"
#include "secrets.h"
#include "esp_crt_bundle.h"
#include "esp_timer.h"
#include "esp_random.h"
#define DHT_PIN GPIO_NUM_4

#define LDR_CHANNEL ADC_CHANNEL_6 // GPIO34
#define POT_CHANNEL ADC_CHANNEL_7 // GPIO35

#define QUEUE_LENGTH 5
#define ACQUISITION_PERIOD_MS 5000

static const char *TAG = "AIRQUALITY";

static adc_oneshot_unit_handle_t adc_handle;
static QueueHandle_t sensor_queue;
#define WIFI_CONNECTED_BIT BIT0

static EventGroupHandle_t wifi_event_group;
static esp_mqtt_client_handle_t mqtt_client;

static QueueHandle_t result_queue;
static QueueHandle_t sampling_period_queue;
#define SAMPLING_PERIOD_BON_MS 10000
#define SAMPLING_PERIOD_MOYEN_MS 5000
#define SAMPLING_PERIOD_MAUVAIS_MS 2000
#define SAMPLING_PERIOD_INVALID_MS 5000

#define MQTT_BROKER_URI \
    "mqtts://a104e614.ala.eu-central-1.emqxsl.com:8883"

#define TOPIC_MEASUREMENTS \
    "airquality/classroom_01/measurements"

#define TOPIC_CLASS \
    "airquality/classroom_01/class"

#define TOPIC_ALERT \
    "airquality/classroom_01/alert"

#define MQTT_CONNECTED_BIT BIT1

static EventGroupHandle_t mqtt_event_group;
static char boot_id[9] = "00000000";

/* البيانات التي تنتقل بين المهام */
typedef struct
{
    char sample_id[24];
    float temperature;
    float humidity;
    int light;
    int potentiometer;
    bool dht_valid;
    uint32_t timestamp_ms;
} SensorData;

typedef struct
{
    SensorData sensor;
    char classification[32];
    bool alert;
    float inference_time_ms;
} InferenceResult;

/* تهيئة ADC */
static void adc_init(void)
{
    adc_oneshot_unit_init_cfg_t unit_config = {
        .unit_id = ADC_UNIT_1};

    ESP_ERROR_CHECK(
        adc_oneshot_new_unit(&unit_config, &adc_handle));

    adc_oneshot_chan_cfg_t channel_config = {
        .bitwidth = ADC_BITWIDTH_DEFAULT,
        .atten = ADC_ATTEN_DB_12};

    ESP_ERROR_CHECK(
        adc_oneshot_config_channel(
            adc_handle, LDR_CHANNEL, &channel_config));

    ESP_ERROR_CHECK(
        adc_oneshot_config_channel(
            adc_handle, POT_CHANNEL, &channel_config));
}

/* قراءة DHT22 */
static bool dht22_read(float *temperature, float *humidity)
{
    uint8_t data[5] = {0};

    gpio_set_direction(DHT_PIN, GPIO_MODE_OUTPUT);
    gpio_set_level(DHT_PIN, 0);
    vTaskDelay(pdMS_TO_TICKS(20));

    gpio_set_level(DHT_PIN, 1);
    esp_rom_delay_us(30);

    gpio_set_direction(DHT_PIN, GPIO_MODE_INPUT);

    int timeout = 0;

    while (gpio_get_level(DHT_PIN) == 1 && timeout++ < 100)
        esp_rom_delay_us(1);

    timeout = 0;
    while (gpio_get_level(DHT_PIN) == 0 && timeout++ < 100)
        esp_rom_delay_us(1);

    timeout = 0;
    while (gpio_get_level(DHT_PIN) == 1 && timeout++ < 100)
        esp_rom_delay_us(1);

    for (int i = 0; i < 40; i++)
    {
        timeout = 0;

        while (gpio_get_level(DHT_PIN) == 0 && timeout++ < 100)
            esp_rom_delay_us(1);

        if (timeout >= 100)
            return false;

        esp_rom_delay_us(40);

        data[i / 8] <<= 1;

        if (gpio_get_level(DHT_PIN))
            data[i / 8] |= 1;

        timeout = 0;

        while (gpio_get_level(DHT_PIN) == 1 && timeout++ < 100)
            esp_rom_delay_us(1);
    }

    uint8_t checksum =
        data[0] + data[1] + data[2] + data[3];

    if (checksum != data[4])
        return false;

    uint16_t raw_humidity =
        (data[0] << 8) | data[1];

    uint16_t raw_temperature =
        (data[2] << 8) | data[3];

    *humidity = raw_humidity / 10.0f;
    *temperature = (raw_temperature & 0x7FFF) / 10.0f;

    if (raw_temperature & 0x8000)
        *temperature *= -1;

    return true;
}

/* المهمة الأولى: جمع البيانات */

static void acquisition_task(void *pvParameters)
{
    TickType_t last_wake_time = xTaskGetTickCount();

    uint32_t current_period_ms = SAMPLING_PERIOD_INVALID_MS;
    uint32_t sample_seq = 0;

    while (1)
    {
        /* استقبال فترة أخذ عينات جديدة إن وجدت */
        uint32_t new_period_ms;

        if (xQueueReceive(
                sampling_period_queue,
                &new_period_ms,
                0) == pdPASS)
        {
            current_period_ms = new_period_ms;

            ESP_LOGI(
                TAG,
                "Adaptive Sampling: %lu ms",
                (unsigned long)current_period_ms);
        }

        SensorData data = {0};

        int ldr_raw = 0;
        int pot_raw = 0;

        ESP_ERROR_CHECK(
            adc_oneshot_read(
                adc_handle, LDR_CHANNEL, &ldr_raw));

        ESP_ERROR_CHECK(
            adc_oneshot_read(
                adc_handle, POT_CHANNEL, &pot_raw));

        data.light = ldr_raw;
        data.potentiometer = pot_raw;

        data.dht_valid = dht22_read(
            &data.temperature,
            &data.humidity);

        if (!data.dht_valid)
        {
            data.temperature = NAN;
            data.humidity = NAN;
        }

        data.timestamp_ms =
            (uint32_t)(xTaskGetTickCount() *
                       portTICK_PERIOD_MS);

        sample_seq++;
        snprintf(
            data.sample_id,
            sizeof(data.sample_id),
            "%s-%lu",
            boot_id,
            (unsigned long)sample_seq);

        if (xQueueSend(
                sensor_queue,
                &data,
                0) == pdPASS)
        {
            ESP_LOGI(TAG, "Data sent to inference queue");
        }
        else
        {
            ESP_LOGW(TAG, "Queue full - sample dropped");
        }

        vTaskDelayUntil(
            &last_wake_time,
            pdMS_TO_TICKS(current_period_ms));
    }
}

/* التصنيف الحقيقي باستخدام TinyML INT8 */
static const char *airquality_inference(const SensorData *data)
{
    if (!data->dht_valid)
        return "INVALID_SENSOR_DATA";

    AQRawInput input = {
        .temperature = data->temperature,
        .humidity = data->humidity,
        .light = (float)data->light,
        .potentiometer = (uint16_t)data->potentiometer};

    AQClass prediction = aq_predict_raw(&input);

    return aq_class_name(prediction);
}

static uint32_t get_sampling_period(const char *classification)
{
    if (strcmp(classification, "BON") == 0)
        return SAMPLING_PERIOD_BON_MS;

    if (strcmp(classification, "MOYEN") == 0)
        return SAMPLING_PERIOD_MOYEN_MS;

    if (strcmp(classification, "MAUVAIS") == 0)
        return SAMPLING_PERIOD_MAUVAIS_MS;

    return SAMPLING_PERIOD_INVALID_MS;
}

/* المهمة الثانية: معالجة البيانات والتصنيف باستخدام TinyML */
static void inference_task(void *pvParameters)
{
    SensorData received_data;

    while (1)
    {
        if (xQueueReceive(
                sensor_queue,
                &received_data,
                portMAX_DELAY) == pdPASS)
        {
            InferenceResult result = {0};

            result.sensor = received_data;

            int64_t infer_start_us = esp_timer_get_time();
            const char *classification =
                airquality_inference(&received_data);
            int64_t infer_end_us = esp_timer_get_time();

            result.inference_time_ms = received_data.dht_valid
                                           ? ((float)(infer_end_us - infer_start_us) / 1000.0f)
                                           : 0.0f;

            snprintf(
                result.classification,
                sizeof(result.classification),
                "%s",
                classification);

            /* التنبيه عند تصنيف جودة الهواء MAUVAIS */
            result.alert =
                strcmp(classification, "MAUVAIS") == 0;

            ESP_LOGI(
                TAG,
                "========== TINYML INFERENCE ==========");

            ESP_LOGI(
                TAG,
                "Sample ID: %s",
                received_data.sample_id);

            ESP_LOGI(
                TAG,
                "Temperature: %.2f C",
                received_data.temperature);

            ESP_LOGI(
                TAG,
                "Humidity: %.2f %%",
                received_data.humidity);

            ESP_LOGI(
                TAG,
                "Light: %d",
                received_data.light);

            ESP_LOGI(
                TAG,
                "Potentiometer: %d",
                received_data.potentiometer);

            ESP_LOGI(
                TAG,
                "Classification: %s",
                result.classification);

            ESP_LOGI(
                TAG,
                "Inference time: %.3f ms",
                result.inference_time_ms);

            ESP_LOGI(
                TAG,
                "Alert: %s",
                result.alert ? "YES" : "NO");
            uint32_t next_period_ms =
                get_sampling_period(result.classification);

            /* إرسال فترة أخذ العينات الجديدة */
            if (xQueueOverwrite(
                    sampling_period_queue,
                    &next_period_ms) == pdPASS)
            {
                ESP_LOGI(
                    TAG,
                    "Next sampling period: %lu ms",
                    (unsigned long)next_period_ms);
            }
            if (xQueueSend(
                    result_queue,
                    &result,
                    pdMS_TO_TICKS(100)) != pdPASS)
            {
                ESP_LOGW(TAG, "Result queue full");
            }
        }
    }
}

static void wifi_event_handler(
    void *arg,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data)
{
    if (event_base == WIFI_EVENT &&
        event_id == WIFI_EVENT_STA_START)
    {

        esp_wifi_connect();
    }
    else if (event_base == WIFI_EVENT &&
             event_id == WIFI_EVENT_STA_DISCONNECTED)
    {

        xEventGroupClearBits(
            wifi_event_group,
            WIFI_CONNECTED_BIT);

        ESP_LOGW(TAG, "WiFi disconnected, reconnecting...");
        esp_wifi_connect();
    }
    else if (event_base == IP_EVENT &&
             event_id == IP_EVENT_STA_GOT_IP)
    {

        ESP_LOGI(TAG, "WiFi connected successfully");

        xEventGroupSetBits(
            wifi_event_group,
            WIFI_CONNECTED_BIT);
    }
}

static void wifi_init(void)
{
    wifi_event_group = xEventGroupCreate();

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();

    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(
        esp_event_handler_register(
            WIFI_EVENT,
            ESP_EVENT_ANY_ID,
            &wifi_event_handler,
            NULL));

    ESP_ERROR_CHECK(
        esp_event_handler_register(
            IP_EVENT,
            IP_EVENT_STA_GOT_IP,
            &wifi_event_handler,
            NULL));

    wifi_config_t wifi_config = {
        .sta = {
            .ssid = "Wokwi-GUEST",
            .password = "",
            .channel = 6,
            .threshold.authmode = WIFI_AUTH_OPEN}};

    ESP_ERROR_CHECK(
        esp_wifi_set_mode(WIFI_MODE_STA));

    ESP_ERROR_CHECK(
        esp_wifi_set_config(
            WIFI_IF_STA,
            &wifi_config));

    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_LOGI(TAG, "Connecting to Wokwi-GUEST...");

    EventBits_t bits = xEventGroupWaitBits(
        wifi_event_group,
        WIFI_CONNECTED_BIT,
        pdFALSE,
        pdTRUE,
        pdMS_TO_TICKS(30000));

    if (!(bits & WIFI_CONNECTED_BIT))
    {
        ESP_LOGE(TAG, "WiFi connection timeout");
        abort();
    }
}

static void mqtt_event_handler(
    void *handler_args,
    esp_event_base_t base,
    int32_t event_id,
    void *event_data)
{
    esp_mqtt_event_handle_t event =
        (esp_mqtt_event_handle_t)event_data;

    switch ((esp_mqtt_event_id_t)event_id)
    {
    case MQTT_EVENT_CONNECTED:
        ESP_LOGI(TAG, "MQTT connected to broker");

        xEventGroupSetBits(
            mqtt_event_group,
            MQTT_CONNECTED_BIT);
        break;

    case MQTT_EVENT_DISCONNECTED:
        ESP_LOGW(TAG, "MQTT disconnected");

        xEventGroupClearBits(
            mqtt_event_group,
            MQTT_CONNECTED_BIT);
        break;
    case MQTT_EVENT_PUBLISHED:
        ESP_LOGI(TAG, "MQTT message published");
        break;

    case MQTT_EVENT_ERROR:
        ESP_LOGE(TAG, "MQTT error");
        break;

    default:
        break;
    }
}
static void mqtt_init(void)
{
    esp_mqtt_client_config_t mqtt_config = {
        .broker = {
            .address.uri = MQTT_BROKER_URI,
            .verification.crt_bundle_attach =
                esp_crt_bundle_attach,
        },

        .credentials = {
            .username = MQTT_USERNAME,
            .client_id = "airquality_esp32_01",
            .authentication.password = MQTT_PASSWORD,
        },

        .session = {
            .keepalive = 60,
        },
    };

    mqtt_client = esp_mqtt_client_init(&mqtt_config);

    ESP_ERROR_CHECK(
        esp_mqtt_client_register_event(
            mqtt_client,
            ESP_EVENT_ANY_ID,
            mqtt_event_handler,
            NULL));

    ESP_ERROR_CHECK(
        esp_mqtt_client_start(mqtt_client));
}

static void communication_task(void *pvParameters)
{
    InferenceResult result;

    while (1)
    {

        if (xQueueReceive(
                result_queue,
                &result,
                portMAX_DELAY) == pdPASS)
        {

            if (!result.sensor.dht_valid)
            {
                ESP_LOGW(TAG,
                         "Publishing sample with invalid DHT22 data");
            }

            char measurements_json[256];
            int meas_len = 0;

            if (result.sensor.dht_valid)
            {
                meas_len = snprintf(
                    measurements_json,
                    sizeof(measurements_json),
                    "{\"sample_id\":\"%s\","
                    "\"temperature\":%.1f,"
                    "\"humidity\":%.1f,"
                    "\"light\":%d,"
                    "\"potentiometer\":%d,"
                    "\"timestamp_ms\":%lu}",
                    result.sensor.sample_id,
                    result.sensor.temperature,
                    result.sensor.humidity,
                    result.sensor.light,
                    result.sensor.potentiometer,
                    (unsigned long)result.sensor.timestamp_ms);
            }
            else
            {
                meas_len = snprintf(
                    measurements_json,
                    sizeof(measurements_json),
                    "{\"sample_id\":\"%s\","
                    "\"temperature\":null,"
                    "\"humidity\":null,"
                    "\"light\":%d,"
                    "\"potentiometer\":%d,"
                    "\"timestamp_ms\":%lu}",
                    result.sensor.sample_id,
                    result.sensor.light,
                    result.sensor.potentiometer,
                    (unsigned long)result.sensor.timestamp_ms);
            }

            char class_json[256];
            int class_len = 0;

            if (result.sensor.dht_valid)
            {
                class_len = snprintf(
                    class_json,
                    sizeof(class_json),
                    "{\"sample_id\":\"%s\","
                    "\"classification\":\"%s\","
                    "\"alert\":%s,"
                    "\"timestamp_ms\":%lu,"
                    "\"inference_time_ms\":%.3f}",
                    result.sensor.sample_id,
                    result.classification,
                    result.alert ? "true" : "false",
                    (unsigned long)result.sensor.timestamp_ms,
                    result.inference_time_ms);
            }
            else
            {
                class_len = snprintf(
                    class_json,
                    sizeof(class_json),
                    "{\"sample_id\":\"%s\","
                    "\"classification\":\"%s\","
                    "\"alert\":%s,"
                    "\"timestamp_ms\":%lu,"
                    "\"inference_time_ms\":null}",
                    result.sensor.sample_id,
                    result.classification,
                    result.alert ? "true" : "false",
                    (unsigned long)result.sensor.timestamp_ms);
            }

            if (meas_len < 0 || (size_t)meas_len >= sizeof(measurements_json) ||
                class_len < 0 || (size_t)class_len >= sizeof(class_json))
            {
                ESP_LOGE(TAG, "JSON payload truncated - skipping publish");
                continue;
            }

            if (mqtt_client != NULL)
            {

                int measurement_id =
                    esp_mqtt_client_publish(
                        mqtt_client,
                        TOPIC_MEASUREMENTS,
                        measurements_json,
                        0,
                        0,
                        0);

                int class_id =
                    esp_mqtt_client_publish(
                        mqtt_client,
                        TOPIC_CLASS,
                        class_json,
                        0,
                        1,
                        0);

                if (measurement_id >= 0 &&
                    class_id >= 0)
                {

                    ESP_LOGI(TAG,
                             "Measurement and classification queued for MQTT");
                }
                else
                {
                    ESP_LOGW(TAG,
                             "MQTT publish request failed");
                }

                if (result.alert)
                {
                    esp_mqtt_client_publish(
                        mqtt_client,
                        TOPIC_ALERT,
                        class_json,
                        0,
                        1,
                        0);
                }
            }
            else
            {
                ESP_LOGW(TAG, "MQTT client unavailable");
            }
        }
    }
}

/* نقطة بداية البرنامج */
void app_main(void)
{
    aq_run_self_test();
    ESP_LOGI(TAG, "AirQuality initialization");

    ESP_ERROR_CHECK(nvs_flash_init());

    adc_init();

    sensor_queue = xQueueCreate(
        QUEUE_LENGTH,
        sizeof(SensorData));

    result_queue = xQueueCreate(
        QUEUE_LENGTH,
        sizeof(InferenceResult));

    sampling_period_queue = xQueueCreate(
        1,
        sizeof(uint32_t));

    if (sensor_queue == NULL ||
        result_queue == NULL ||
        sampling_period_queue == NULL)
    {
        ESP_LOGE(TAG, "Queue creation failed");
        return;
    }

    /* Network initialization */
    wifi_init();

    snprintf(boot_id, sizeof(boot_id), "%08lx", (unsigned long)esp_random());
    ESP_LOGI(TAG, "Edge boot_id: %s", boot_id);

    mqtt_event_group = xEventGroupCreate();

    if (mqtt_event_group == NULL)
    {
        ESP_LOGE(TAG, "MQTT event group creation failed");
        return;
    }

    /* MQTT initialization */
    mqtt_init();

    /* Acquisition Task */
    xTaskCreate(
        acquisition_task,
        "acquisition_task",
        4096,
        NULL,
        5,
        NULL);

    /* Inference Task */
    xTaskCreate(
        inference_task,
        "inference_task",
        4096,
        NULL,
        4,
        NULL);

    /* Communication Task */
    xEventGroupWaitBits(
        mqtt_event_group,
        MQTT_CONNECTED_BIT,
        pdFALSE,
        pdTRUE,
        portMAX_DELAY);
    xTaskCreate(
        communication_task,
        "communication_task",
        4096,
        NULL,
        3,
        NULL);

    ESP_LOGI(TAG, "All three tasks started");
}