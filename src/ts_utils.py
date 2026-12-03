"""Hàm tiện ích cho phần chuỗi thời gian."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss

try:  # statsmodels >= 0.15 chuyển mackinnonp/mackinnoncrit sang adfvalues
    from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
except ImportError:  # statsmodels cũ hơn
    from statsmodels.tsa.stattools import mackinnoncrit, mackinnonp

from .config import DATA_PROCESSED
from .data_utils import load_jena_daily

CLEAN_PATH = DATA_PROCESSED / "jena_daily_clean.parquet"


def load_clean_daily() -> pd.DataFrame:
    """Dữ liệu ngày, đã nội suy tuyến tính vài ngày thiếu (ground truth cho các thí nghiệm)."""
    if CLEAN_PATH.exists():
        return pd.read_parquet(CLEAN_PATH)
    daily = load_jena_daily().interpolate("linear").bfill().ffill()
    daily.to_parquet(CLEAN_PATH)
    return daily


def phillips_perron(y, trend: str = "c", lags: int | None = None) -> dict:
    """Phillips–Perron test (thống kê Z_tau), tự cài đặt theo Phillips & Perron (1988).

    Hồi quy: y_t = c (+ d*t) + rho * y_{t-1} + u_t ;  H0: rho = 1 (có nghiệm đơn vị).
    Hiệu chỉnh t-stat bằng ước lượng phương sai dài hạn Newey-West thay vì thêm các lag sai phân như ADF.
    p-value / critical values lấy từ bảng MacKinnon (giống ADF).
    """
    y = np.asarray(y, dtype=float)
    ylag, ycur = y[:-1], y[1:]
    nobs = len(ycur)
    cols = [ylag]
    if trend in ("c", "ct"):
        cols.append(np.ones(nobs))
    if trend == "ct":
        cols.append(np.arange(1, nobs + 1))
    X = np.column_stack(cols)
    res = sm.OLS(ycur, X).fit()
    k = X.shape[1]
    resid = res.resid
    s2 = resid @ resid / (nobs - k)
    gamma0 = resid @ resid / nobs
    if lags is None:
        lags = int(np.ceil(12.0 * (nobs / 100.0) ** 0.25))
    lam2 = gamma0
    for j in range(1, lags + 1):
        gj = resid[j:] @ resid[:-j] / nobs
        lam2 += 2.0 * (1.0 - j / (lags + 1.0)) * gj
    lam = np.sqrt(lam2)
    tstat = (res.params[0] - 1.0) / res.bse[0]   # kiểm định H0: rho = 1
    se_rho = res.bse[0]
    stat = np.sqrt(gamma0 / lam2) * tstat - 0.5 * (lam2 - gamma0) / lam * (nobs * se_rho / np.sqrt(s2))
    reg = {"n": "n", "c": "c", "ct": "ct"}[trend]
    pval = mackinnonp(stat, regression=reg, N=1)
    crit = mackinnoncrit(N=1, regression=reg, nobs=nobs)
    return {"stat": float(stat), "pvalue": float(pval), "lags": lags,
            "crit": {"1%": crit[0], "5%": crit[1], "10%": crit[2]}}


def stationarity_report(y, name: str = "series", alpha: float = 0.05) -> dict:
    """Chạy ADF, KPSS, PP và đưa ra kết luận tổng hợp.

    ADF/PP : H0 = có nghiệm đơn vị (không dừng)  -> p < alpha  => dừng
    KPSS   : H0 = dừng quanh hằng số             -> p > alpha  => dừng
    """
    y = pd.Series(y).dropna()
    adf_stat, adf_p, *_ = adfuller(y, autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # KPSS cảnh báo khi p-value nằm ngoài bảng tra (p>0.1 hoặc p<0.01)
        kpss_stat, kpss_p, *_ = kpss(y, regression="c", nlags="auto")
    pp = phillips_perron(y.values)
    adf_ok, pp_ok, kpss_ok = adf_p < alpha, pp["pvalue"] < alpha, kpss_p > alpha
    if adf_ok and pp_ok and kpss_ok:
        verdict = "Dừng"
    elif not adf_ok and not pp_ok and not kpss_ok:
        verdict = "Không dừng"
    else:
        verdict = "Mâu thuẫn"
    return {"series": name, "ADF_stat": adf_stat, "ADF_p": adf_p, "KPSS_stat": kpss_stat, "KPSS_p": kpss_p,
            "PP_stat": pp["stat"], "PP_p": pp["pvalue"], "verdict": verdict}
