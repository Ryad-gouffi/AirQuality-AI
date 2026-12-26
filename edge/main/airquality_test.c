
#include "airquality_test.h"
#include "airquality_inference.h"
#include "aq_test_vectors.h"

#include "esp_log.h"

static const char *TAG = "AQ_TEST";

void aq_run_self_test(void)
{
    int passed = 0;
    int failed = 0;

    ESP_LOGI(TAG, "========== INT8 SELF TEST ==========");

    for (int i = 0; i < AQ_TEST_COUNT; i++)
    {

        AQClass predicted =
            aq_predict_scaled(aq_test_inputs[i]);

        int expected = aq_expected[i];

        if ((int)predicted == expected)
        {
            passed++;

            ESP_LOGI(
                TAG,
                "Sample %d: PASS | Expected=%d Actual=%d",
                i + 1,
                expected,
                predicted);
        }
        else
        {
            failed++;

            ESP_LOGE(
                TAG,
                "Sample %d: FAIL | Expected=%d Actual=%d",
                i + 1,
                expected,
                predicted);
        }
    }

    ESP_LOGI(TAG, "========== TEST RESULTS ==========");
    ESP_LOGI(TAG, "Passed: %d/%d", passed, AQ_TEST_COUNT);
    ESP_LOGI(TAG, "Failed: %d/%d", failed, AQ_TEST_COUNT);

    ESP_LOGI(
        TAG,
        "Agreement: %.2f%%",
        100.0f * passed / AQ_TEST_COUNT);
}
