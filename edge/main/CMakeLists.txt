idf_component_register(
    SRCS
        "main.c"
        "airquality_model.c"
        "airquality_inference.c"
        "airquality_test.c"
    INCLUDE_DIRS "."
    REQUIRES mqtt mbedtls
)