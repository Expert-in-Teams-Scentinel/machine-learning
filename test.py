from ml_service import *

model = TwoStageModel.load("models/bundle.pkl")
result = model.predict(metrics={"gm_no2": 272,
      "gm_voc": 607,
      "gm_co": 621,
      "gm_etoh": 268,
      "bme_temp_c": 22.03,
      "bme_hum_pct": 53.23,
      "bme_press_kpa": 102.19,
      "bme_gas_kohm": 81.04,
      "sgp30_tvoc_ppb": 574,
      "sgp30_co2eq_ppm": 1685,
      "adc_gpio34": 210,
      "adc_gpio35": 0,
      "adc_gpio32": 2306,
      "adc_gpio33": 5,
      "adc_gpio25": 0}, mode="stage1")
print(result.prediction)