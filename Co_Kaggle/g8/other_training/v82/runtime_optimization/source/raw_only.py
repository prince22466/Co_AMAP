# The promoted V82 uses the raw heat head only; A3 ID/RLS, covariance,
# and normalized variants are explicitly disabled. Do not compute an
# estimator whose outputs cannot influence the selected controller.
if A3_MODE == 'raw_heat':
    AdaptiveMaterialZoneResponse.predict = AdaptiveMaterialZoneResponse.__mro__[1].predict
