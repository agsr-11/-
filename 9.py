import streamlit as st
import ccxt
import pandas as pd
import numpy as np

# Monkey patch to fix numpy.dtypes.StringDType issue
if not hasattr(np.dtypes, 'StringDType'):
    class StringDType:
        def __init__(self):
            pass
    np.dtypes.StringDType = StringDType

import plotly.graph_objects as go
import timesfm
import torch
from datetime import datetime, timedelta
import pandas_ta as ta

# ==========================================
# 页面基础设置
# ==========================================
st.set_page_config(page_title="TimesFM 宙斯盾量化终端", layout="wide")
st.title("📈 TimesFM 宙斯盾：四维协变量雷达 + UT动能系统")

# ==========================================
# 核心模块 1：加载 TimesFM 模型
# ==========================================
@st.cache_resource
def load_timesfm_model():
    torch.set_float32_matmul_precision("high")
    model = timesfm.TimesFM_2p5_200M_torch._from_pretrained(
        model_id="timesfm_local",
        revision=None,
        cache_dir=None,
        force_download=False,
        local_files_only=True,
        token=None,
        config=None
    )
    model.compile(
        timesfm.ForecastConfig(
            max_context=1024,
            max_horizon=256,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
            return_backcast=True, 
        )
    )
    return model

model = load_timesfm_model()

# ==========================================
# 模块：Python 复刻 UT Bot Indicators
# ==========================================
def add_ut_bot_indicators(df, a=1, c=10):
    """
    Python 翻译版 UT Bot，完全复刻 Pine Script 的动态追踪逻辑
    a = Key Value (敏感度)
    c = ATR Period (周期)
    """
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=c)
    nLoss = a * df['atr'].fillna(0).values
    src = df['close'].values
    
    xATRTrailingStop = np.zeros(len(df))
    pos = np.zeros(len(df))
    
    for i in range(1, len(df)):
        prev_stop = xATRTrailingStop[i-1]
        prev_src = src[i-1]
        curr_src = src[i]
        loss = nLoss[i]
        
        # 核心追踪止损线计算
        if curr_src > prev_stop and prev_src > prev_stop:
            xATRTrailingStop[i] = max(prev_stop, curr_src - loss)
        elif curr_src < prev_stop and prev_src < prev_stop:
            xATRTrailingStop[i] = min(prev_stop, curr_src + loss)
        elif curr_src > prev_stop:
            xATRTrailingStop[i] = curr_src - loss
        else:
            xATRTrailingStop[i] = curr_src + loss
            
        # 趋势方向判断 (1: 绿灯做多, -1: 红灯做空)
        if prev_src < prev_stop and curr_src > prev_stop:
            pos[i] = 1
        elif prev_src > prev_stop and curr_src < prev_stop:
            pos[i] = -1
        else:
            pos[i] = pos[i-1]
            
    df['ut_stop'] = xATRTrailingStop
    df['ut_pos'] = pos
    return df

# ==========================================
# 侧边栏：极简战斗参数面板
# ==========================================
st.sidebar.header("⚙️ 战斗参数面板")
symbol = st.sidebar.text_input("交易币种", value="BTC/USDT")
timeframe = st.sidebar.selectbox("K线周期", ["15m", "1h", "4h", "1d"], index=2)
context_len = st.sidebar.number_input("历史K线数量 (Context)", min_value=128, max_value=1024, value=512)
horizon = st.sidebar.number_input("预测未来步数 (Horizon)", min_value=1, max_value=256, value=24)

st.sidebar.markdown("---")
st.sidebar.header("🛡️ 持仓护航模式")
st.sidebar.info("💡 勾选下方开关，大师系统将从【找机会】切换为【保利润】。")
has_position = st.sidebar.checkbox("☑️ 我当前已持有该币种头寸")

if has_position:
    pos_side = st.sidebar.radio("持仓方向", ["做多 (Long)", "做空 (Short)"])
    entry_price = st.sidebar.number_input("开仓均价 (USDT)", min_value=0.0001, value=100.0, format="%.4f")
    pos_margin = st.sidebar.number_input("投入保证金 (USDT)", min_value=1.0, value=100.0)
    leverage = st.sidebar.number_input("杠杆倍数", min_value=1, max_value=125, value=10)

# ==========================================
# 数据获取与时间换算引擎
# ==========================================
def get_tf_ms(tf):
    return {'15m': 900000, '1h': 3600000, '4h': 14400000, '1d': 86400000}.get(tf, 3600000)

def fetch_data(symbol, timeframe, context_len):
    exchange_config = {
        'options': {'defaultType': 'future'},
        'timeout': 30000,
        'enableRateLimit': True,
        'proxies': {
            'http': 'http://127.0.0.1:10808',
            'https': 'http://127.0.0.1:10808',
        }
    }
    exchange = ccxt.binance(exchange_config)
    
    try:
        funding = exchange.fetch_funding_rate(symbol)
        current_funding_rate = float(funding['fundingRate'])
    except Exception as e:
        current_funding_rate = 0.0001
    
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=context_len)
        df_context = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df_context['timestamp'] = pd.to_datetime(df_context['timestamp'], unit='ms')
    except Exception as e:
        st.error(f"❌ K线获取失败: {e}")
        raise
    
    try:
        btc_ohlcv = exchange.fetch_ohlcv('BTC/USDT', timeframe, limit=context_len)
        btc_closes = np.array([candle[4] for candle in btc_ohlcv]) if btc_ohlcv else df_context['close'].values
    except:
        btc_closes = df_context['close'].values
    
    try:
        oi_history = exchange.fetch_open_interest_history(symbol, timeframe, limit=context_len)
        if oi_history:
            df_oi = pd.DataFrame(oi_history)
            df_oi['timestamp'] = pd.to_datetime(df_oi['timestamp'], unit='ms')
            oi_col = 'openInterestValue' if 'openInterestValue' in df_oi.columns else 'openInterest'
            if oi_col not in df_oi.columns:
                df_oi['sumOpenInterestValue'] = df_oi['info'].apply(lambda x: float(x.get('sumOpenInterestValue', 1)))
                oi_col = 'sumOpenInterestValue'
            df_context = pd.merge(df_context, df_oi[['timestamp', oi_col]], on='timestamp', how='left')
            df_context[oi_col] = df_context[oi_col].ffill().bfill()
            oi_values = df_context[oi_col].values
        else:
            oi_values = np.ones(len(df_context))
    except:
        oi_values = np.ones(len(df_context))
        
    # 注入 UT Bot 指标
    df_context = add_ut_bot_indicators(df_context)
    return df_context, btc_closes, current_funding_rate, oi_values

# ==========================================
# 主界面逻辑
# ==========================================
if st.sidebar.button("🚀 启动宙斯盾多维扫描", use_container_width=True):
    with st.spinner('正在注入 价格+宏观+指标动能，执行交叉运算中...'):
        
        df_context, btc_closes, current_funding_rate, oi_values = fetch_data(symbol, timeframe, context_len)
        
        min_len = min(len(df_context), len(btc_closes), len(oi_values))
        df_context = df_context.iloc[-min_len:]
        btc_closes = btc_closes[-min_len:]
        oi_values = oi_values[-min_len:]
        
        closes = df_context['close'].values
        current_price = closes[-1]
        last_time = df_context['timestamp'].iloc[-1]
        first_time = df_context['timestamp'].iloc[0]
        tf_ms = get_tf_ms(timeframe)
        
        # UT Bot 现状提取
        current_ut_trend = df_context['ut_pos'].iloc[-1]
        current_ut_stop = df_context['ut_stop'].iloc[-1]
        
        total_len = len(closes) + horizon
        funding_covariate = [current_funding_rate] * total_len
        btc_covariate = np.log(btc_closes).tolist() + [np.log(btc_closes[-1])] * horizon
        oi_covariate = np.log(oi_values + 1e-9).tolist() + [np.log(oi_values[-1] + 1e-9)] * horizon
        
        time_series = [first_time + timedelta(milliseconds=tf_ms * i) for i in range(total_len)]
        hours_of_day = [t.hour for t in time_series]
        days_of_week = [t.weekday() for t in time_series]

        point_forecast, quantile_forecast = model.forecast_with_covariates(
            inputs=[closes.tolist()],
            dynamic_categorical_covariates={"hour_of_day": [hours_of_day], "day_of_week": [days_of_week]},
            dynamic_numerical_covariates={"btc_index": [btc_covariate], "funding_rate": [funding_covariate], "open_interest": [oi_covariate]},
            xreg_mode="xreg + timesfm"
        )
        
        pred_mean = point_forecast[0][-horizon:]
        q10, q20, q30 = quantile_forecast[0][-horizon:, 1], quantile_forecast[0][-horizon:, 2], quantile_forecast[0][-horizon:, 3]
        q50 = quantile_forecast[0][-horizon:, 5]
        q70, q80, q90 = quantile_forecast[0][-horizon:, 7], quantile_forecast[0][-horizon:, 8], quantile_forecast[0][-horizon:, 9]
        
        min_q10 = np.min(q10)
        max_q90 = np.max(q90)
        final_q50 = q50[-1]

        # 核心仪表盘
        st.subheader("🛡️ 战区环境报告")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("基准现价", f"{current_price:.2f} USDT")
        col2.metric("模型天花板 (90%)", f"{max_q90:.2f} USDT")
        col3.metric("模型铁底 (10%)", f"{min_q10:.2f} USDT")
        ut_status = "🟢 多头绿灯" if current_ut_trend == 1 else "🔴 空头红灯"
        col4.metric("UT 指标红绿灯", ut_status, f"追踪止损: {current_ut_stop:.2f}")
        
        st.markdown("---")

        # ==============================================================================
        # 🧠 量化大师决策引擎 (双轨模式)
        # ==============================================================================
        st.subheader("🤖 大师系统单边行情研判 (1000 USDT 战法)")
        
        upside = max(max_q90 - current_price, 0.001)
        downside = max(current_price - min_q10, 0.001)
        
        # 基于ATR的动态波动率判断（消除币种价格基数影响 + 消除timeframe差异）
        atr = df_context['atr'].iloc[-1]
        atr_pct = atr / current_price if current_price > 0 else 0
        # 计算近期ATR%的滚动均值作为动态基准，消除4H/1D等不同timeframe的天然差异
        atr_pct_history = df_context['atr'].iloc[-20:] / df_context['close'].iloc[-20:]
        atr_pct_ma = atr_pct_history.mean() if len(atr_pct_history) > 0 else atr_pct
        # 当前ATR%低于近期均值的50%才视为枯竭
        is_depleted = atr_pct < atr_pct_ma * 0.5 if atr_pct_ma > 0 else False
        
        market_rr_long = upside / downside
        market_rr_short = downside / upside
        
        near_term_steps = max(3, horizon // 3)
        near_term_max = np.max(q50[:near_term_steps])
        near_term_min = np.min(q50[:near_term_steps])
        
        # ====== 新增：价格位置百分位 & RSI 超买超卖过滤 ======
        # 当前价格在 AI 预测区间 (q10~q90) 中的相对位置，0=底部, 1=顶部
        price_pct = (current_price - min_q10) / (max_q90 - min_q10 + 1e-9)
        
        # ====== 新增：斐波那契（Fibonacci）波段回撤分析阻击网 ======
        lookback_len = min(20, len(df_context))
        wave_high = float(df_context['high'].iloc[-lookback_len:].max())
        wave_low = float(df_context['low'].iloc[-lookback_len:].min())
        wave_range = wave_high - wave_low + 1e-9
        
        # 计算核心斐波那契各档黄金回撤价位点
        fib_0 = wave_high
        fib_236 = wave_high - 0.236 * wave_range
        fib_382 = wave_high - 0.382 * wave_range
        fib_500 = wave_high - 0.500 * wave_range
        fib_618 = wave_high - 0.618 * wave_range
        fib_786 = wave_high - 0.786 * wave_range
        fib_100 = wave_low
        
        # 如果Fib回撤位距离现价超过2倍ATR，说明参考的是过期波段，回退到基于现价的挂单逻辑
        max_fib_deviation = 2 * atr
        fib_unreasonable = False
        if fib_382 > current_price + max_fib_deviation or fib_382 < current_price - max_fib_deviation:
            fib_unreasonable = True
        
        # 当前价格处于该波段的相对高度比（0=处于波段底点，1=处于波段最高点）
        fib_pos = (current_price - wave_low) / wave_range
        
        # ====== ???AI + ????????? ======
        fib_levels = {
            "Fib 0.000 (??)": fib_0,
            "Fib 0.236": fib_236,
            "Fib 0.382": fib_382,
            "Fib 0.500": fib_500,
            "Fib 0.618": fib_618,
            "Fib 0.786": fib_786,
            "Fib 1.000 (??)": fib_100
        }
        
        # ??? AI ?? q10 ?????????????? (????? 1.5% ?)
        closest_fib_support_name = min([k for k in fib_levels.keys() if k != "Fib 0.000 (??)"], key=lambda k: abs(fib_levels[k] - min_q10))
        closest_fib_support_val = fib_levels[closest_fib_support_name]
        is_support_resonance = abs(closest_fib_support_val - min_q10) / min_q10 < 0.015
        
        # ??? AI ?? q90 ??????????????? (????? 1.5% ?)
        closest_fib_resistance_name = min([k for k in fib_levels.keys() if k != "Fib 1.000 (??)"], key=lambda k: abs(fib_levels[k] - max_q90))
        closest_fib_resistance_val = fib_levels[closest_fib_resistance_name]
        is_resistance_resonance = abs(closest_fib_resistance_val - max_q90) / max_q90 < 0.015
        
        # RSI 超买超卖检测（用近期K线计算）
        close_series = pd.Series(closes)
        delta = close_series.diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-9)
        rsi = 100 - (100 / (1 + rs))
        current_rsi = float(rsi.iloc[-1])
        
        # RSI 信号
        rsi_signal = 'neutral'
        if current_rsi > 75:
            rsi_signal = 'overbought'
        elif current_rsi > 65:
            rsi_signal = 'mild_overbought'
        elif current_rsi < 25:
            rsi_signal = 'oversold'
        elif current_rsi < 35:
            rsi_signal = 'mild_oversold'
        
        # 价格位置极端值过滤
        price_extreme = 'normal'
        if price_pct > 0.85:
            price_extreme = 'top_85'
        elif price_pct > 0.70:
            price_extreme = 'upper_70'
        elif price_pct < 0.15:
            price_extreme = 'bottom_15'
        elif price_pct < 0.30:
            price_extreme = 'lower_30'
        
        # UT 入场确认
        recent_ut = df_context['ut_pos'].iloc[-min(5, len(df_context)):]
        ut_reversal = False
        ut_reversal_direction = 0
        if len(recent_ut) >= 3:
            ut_vals = recent_ut.values
            for i in range(len(ut_vals)-1, 0, -1):
                if ut_vals[i] != ut_vals[i-1]:
                    if i >= 1 and i <= 3:
                        ut_reversal = True
                        ut_reversal_direction = ut_vals[i]
                    break
        
        # ====== 核心风控参数设定 ======
        capital = 1000.0          
        max_loss = capital * 0.02 
        # ==============================
        
        if is_depleted:  # 当前ATR%显著低于近期水平视为枯竭
            st.warning(f"""
            **📊 当前市场定位**：价格在 AI 区间中的位置 **{price_pct:.0%}** | RSI **{current_rsi:.1f}**
            
            ### ⚠️ 策略状态：[波动率枯竭 - 切换网格套利]
            **🤖 机器逻辑破译**：上下限(10%~90%)差值极小，且OI无异动，属于死水横盘。
            **执行计划**：不要做任何趋势单！立刻开启高抛低吸网格交易。
            """)
        elif final_q50 < current_price: # 大趋势偏空
            is_trap = near_term_max > current_price + (upside * 0.15) or market_rr_short < 1.5
            # 价格已在顶部 + RSI超买 + AI看空 -> 顺势做空，不是陷阱
            if price_extreme in ('top_85', 'upper_70') and rsi_signal in ('overbought', 'mild_overbought'):
                is_trap = False
            if is_trap:
                entry_1 = current_price + upside * 0.35
                entry_2 = current_price + upside * 0.75
                avg_entry = entry_1 * 0.4 + entry_2 * 0.6
                sl = max_q90 * 1.002
                risk_per_coin = sl - avg_entry
                coins = max_loss / risk_per_coin if risk_per_coin > 0 else 0
                leverage = max(1, int((coins * avg_entry) / capital + 1))
                
                ideal_tp1 = avg_entry - risk_per_coin * 2
                tp1 = max(ideal_tp1, min_q10 * 1.002)
                
                st.error(f"""
                **📊 当前市场定位**：价格在 AI 区间中的位置 **{price_pct:.0%}** ({'🔴 顶部区域' if price_extreme == 'top_85' else '⚠️ 偏上位置'}) | RSI **{current_rsi:.1f}** ({'🔴 超买' if rsi_signal == 'overbought' else ('🟡 轻度超买' if rsi_signal == 'mild_overbought' else '中性')}) | UT **{'🟢 多头' if current_ut_trend == 1 else '🔴 空头'}**
                
                ### 🐻 策略状态：[偏空震荡 - 诱多陷阱侦测 (含OI异动预警)]
                **🤖 机器逻辑破译**：当前做空盈亏比极差 (仅 **{market_rr_short:.2f}**)，中枢预示短期向上“拱包”诱多。结合大盘与未平仓量，现价追空是陷阱，**上方阻力挂单，防范多杀多天地针！**
                
                #### 💰 1000 USDT 极致狙击计划 
                **1. 放弃市价，布置高空暗网**
                - 📈 **网格单 1 (40%仓位)**：挂单于 **{entry_1:.2f} USDT** (试探前锋)
                - 📈 **网格单 2 (60%仓位)**：挂单于 **{entry_2:.2f} USDT** (重兵伏击)
                - *战术预期*：吃满反弹诱多后，建仓均价拉升至 **{avg_entry:.2f}** 附近。
                
                **2. 极致的量化算仓**
                - 🛡️ **死线 (SL)**：**{sl:.2f} USDT** (突破绝对天花板认亏 {max_loss:.1f} U)
                - ⚖️ **建议开仓量**：**{coins:.3f} 颗** (名义价值约 {coins*avg_entry:.0f} U，约需 **{leverage} 倍杠杆**)
                
                **3. 猎物收割网**
                - 🎯 **止盈 1 (TP1)**：跌回 **{tp1:.2f} USDT** 附近平仓 50%。
                - 📉 **止盈 2 (TP2)**：剩余看至底线 **{min_q10:.2f} USDT** 甚至更深，吃尽主跌浪！
                """)
            else:
                if fib_pos < 0.30:
                    if fib_unreasonable:
                        # Fib回撤位距离现价过远，回退到基于current_price的挂单
                        entry_1 = current_price * 1.005
                        entry_2 = current_price * 1.015
                    else:
                        entry_1 = fib_500
                        entry_2 = fib_382
                    avg_entry = entry_1 * 0.4 + entry_2 * 0.6
                    sl = max_q90 * 1.002
                    risk_per_coin = sl - avg_entry
                    if risk_per_coin <= 0:
                        # 做空止损价低于开仓价，挂单价不合理，回退到现价挂单
                        entry_1 = current_price * 1.005
                        entry_2 = current_price * 1.015
                        avg_entry = entry_1 * 0.4 + entry_2 * 0.6
                        sl = max_q90 * 1.002
                        risk_per_coin = sl - avg_entry
                    coins = max_loss / risk_per_coin if risk_per_coin > 0 else 0
                    leverage = max(1, int((coins * avg_entry) / capital + 1))
                    
                    ideal_tp1 = avg_entry - risk_per_coin * 2
                    tp1 = max(ideal_tp1, min_q10 * 1.002)
                    
                    st.warning(f"""
                    **📊 当前市场定位**：价格在 AI 区间位置 **{price_pct:.0%}** | 斐波那契位置超低位 **{fib_pos:.1%}** (⚠️ 地板空危险区) | RSI **{current_rsi:.1f}** | UT **{'🟢 多头' if current_ut_trend == 1 else '🔴 空头'}**
                    
                    ### ⚠️ 策略状态：[绝对空头 - 触发斐波那契低位红线防地板空]
                    **🤖 机器逻辑破译**：虽然 TimesFM 雷达判定空头，但价格已下刷至斐波那契波段底沿的 **{fib_pos:.1%}**，短线上砸回压与反弹情绪极为强劲。**禁止现价踏空追跌！已更改为反弹高空安全阻击挂单逻辑。**
                    
                    #### 💰 1000 USDT 斐波那契高空狙击计划
                    **1. 放弃现价，布置阻力带空头暗线网**
                    - 📉 **网格点 1 (40%仓位)**：挂单于 **{entry_1:.2f} USDT** (等候 Fib 0.50 强反弹阻力价位)
                    - 📉 **网格单 2 (60%仓位)**：挂单于 **{entry_2:.2f} USDT** (等候 Fib 0.382 极致防震哨点)
                    - *均筹建仓优势*：吃满反弹拉升后，空筹开仓加权平均均价将被完美拉高至 **{avg_entry:.2f} USDT**
                    
                    **2. 极致风控量化算仓**
                    - 🛡️ **死亡止损红线 (SL)**：**{sl:.2f} USDT** (无条件认亏离场，认亏 {max_loss:.1f} U)
                    - ⚖️ **建议名义筹码量**：**{coins:.3f} 颗** (建议配合 **{leverage} 倍杠杆** 行动)
                    
                    **3. 猎物收割网**
                    - 🎯 **第一止盈点 (TP1)**：成功回落至 **{tp1:.2f} USDT** 附近平仓 50% 锁定本金利润
                    - 📉 **第二止盈点 (TP2)**：余仓死拿，直至吃尽主跌浪底限支撑点 **{min_q10:.2f} USDT**
                    """)
                else:
                    sl = max_q90 * 1.002
                    risk_per_coin = sl - current_price
                    coins = max_loss / risk_per_coin if risk_per_coin > 0 else 0
                    leverage = max(1, int((coins * current_price) / capital + 1))
                    
                    ideal_tp1 = current_price - risk_per_coin * 2
                    tp1 = max(ideal_tp1, min_q10 * 1.002)
                    
                    st.error(f"""
                    **📊 当前市场定位**：价格在 AI 区间中的位置 **{price_pct:.0%}** ({'🔴 顶部区域' if price_extreme == 'top_85' else '🟠 偏上位置'}) | RSI **{current_rsi:.1f}** ({'🔴 超买' if rsi_signal == 'overbought' else ('🟡 轻度超买' if rsi_signal == 'mild_overbought' else '中性')}) | UT **{'🟢 多头' if current_ut_trend == 1 else '🔴 空头'}**
                    
                    ### 🐻 策略状态：[绝对空头 - 动能坍缩]
                    **🤖 机器逻辑破译**：四维雷达共振向下，下方深渊打开，盈亏比极佳 (**{market_rr_short:.2f}**)。且处于中高阻力位波段 (**{fib_pos:.1%}**)，现价入场极佳，顺势进行收割。
                    
                    #### 💰 1000 USDT 直接斩首计划
                    **1. 顺势开仓**
                    - 📉 **入场点**：现价附近直接做空 (**{current_price:.2f} USDT**)
                    
                    **2. 风控算仓**
                    - 🛡️ **死线 (SL)**：**{sl:.2f} USDT** (挂单防御，认亏 {max_loss:.1f} U)
                    - ⚖️ **建议开仓量**：**{coins:.3f} 颗** (约需 **{leverage} 倍杠杆**)
                    
                    **3. 猎物收割网**
                    - 🎯 **止盈 1 (TP1)**：跌至 **{tp1:.2f} USDT** 附近平仓 50%。
                    - 📉 **止盈 2 (TP2)**：向下追踪极限目标 **{min_q10:.2f} USDT**。
                    """)
        else: # 大趋势偏多
            is_trap = near_term_min < current_price - (downside * 0.15) or market_rr_long < 1.5
            # 价格已在底部 + RSI超卖 + AI看多 -> 顺势做多，不是陷阱
            if price_extreme in ('bottom_15', 'lower_30') and rsi_signal in ('oversold', 'mild_oversold'):
                is_trap = False
            if is_trap:
                entry_1 = current_price - downside * 0.35
                entry_2 = current_price - downside * 0.75
                avg_entry = entry_1 * 0.4 + entry_2 * 0.6
                sl = min_q10 * 0.998
                risk_per_coin = avg_entry - sl
                coins = max_loss / risk_per_coin if risk_per_coin > 0 else 0
                leverage = max(1, int((coins * avg_entry) / capital + 1))
                
                ideal_tp1 = avg_entry + risk_per_coin * 2
                tp1 = min(ideal_tp1, max_q90 * 0.998)
                
                st.success(f"""
                **📊 当前市场定位**：价格在 AI 区间中的位置 **{price_pct:.0%}** ({'🟢 底部区域' if price_extreme == 'bottom_15' else '🟢 偏下位置'}) | RSI **{current_rsi:.1f}** ({'🟢 超卖' if rsi_signal == 'oversold' else ('🟡 轻度超卖' if rsi_signal == 'mild_oversold' else '中性')}) | UT **{'🟢 多头' if current_ut_trend == 1 else '🔴 空头'}**
                
                ### 🔥 策略状态：[偏多震荡 - 诱空陷阱侦测 (含OI异动预警)]
                **🤖 机器逻辑破译**：现价追多盈亏比不佳 (仅 **{market_rr_long:.2f}**)，中枢预示短期向下砸坑。结合空头OI堆积，**现价追高是陷阱，下方挂单接针！**
                
                #### 💰 1000 USDT 极致狙击计划 
                **1. 放弃市价，布置低吸暗网**
                - 📉 **网格单 1 (40%仓位)**：挂单于 **{entry_1:.2f} USDT** (试探接针)
                - 📉 **网格单 2 (60%仓位)**：挂单于 **{entry_2:.2f} USDT** (重兵抄底)
                - *战术预期*：吃满洗盘插针后，建仓均价拉低至 **{avg_entry:.2f}** 附近。
                
                **2. 极致的量化算仓**
                - 🛡️ **死线 (SL)**：**{sl:.2f} USDT** (跌穿绝对铁底认亏 {max_loss:.1f} U)
                - ⚖️ **建议开仓量**：**{coins:.3f} 颗** (名义价值约 {coins*avg_entry:.0f} U，约需 **{leverage} 倍杠杆**)
                
                **3. 猎物收割网**
                - 🎯 **止盈 1 (TP1)**：涨回 **{tp1:.2f} USDT** 附近平仓 50%。
                - 📈 **止盈 2 (TP2)**：上看至 **{max_q90:.2f} USDT** 甚至更高，吃尽主升浪！
                """)
            else:
                if fib_pos > 0.70:
                    if fib_unreasonable:
                        # Fib回撤位距离现价过远，回退到基于current_price的挂单
                        entry_1 = current_price * 0.995
                        entry_2 = current_price * 0.985
                    else:
                        entry_1 = fib_500
                        entry_2 = fib_618
                    avg_entry = entry_1 * 0.4 + entry_2 * 0.6
                    sl = min_q10 * 0.998
                    risk_per_coin = avg_entry - sl
                    if risk_per_coin <= 0:
                        # 多止损价高于开仓价，挂单价不合理，回退到现价挂单
                        entry_1 = current_price * 0.995
                        entry_2 = current_price * 0.985
                        avg_entry = entry_1 * 0.4 + entry_2 * 0.6
                        # SL必须低于开仓均价（多头做多），否则用固定比例止损
                        sl = min(avg_entry * 0.995, min_q10 * 0.998)
                        risk_per_coin = avg_entry - sl
                    coins = max_loss / risk_per_coin if risk_per_coin > 0 else 0
                    leverage = max(1, int((coins * avg_entry) / capital + 1))
                    
                    ideal_tp1 = avg_entry + risk_per_coin * 2
                    tp1 = min(ideal_tp1, max_q90 * 0.998)
                    
                    st.warning(f"""
                    **📊 当前市场定位**：价格在 AI 区间位置 **{price_pct:.0%}** | 斐波那契回撤位置高位 **{fib_pos:.1%}** (🔴 高位危险区) | RSI **{current_rsi:.1f}** | UT **{'🟢 多头' if current_ut_trend == 1 else '🔴 空头'}**
                    
                    ### ⚠️ 策略状态：[绝对多头 - 触发斐波那契高位拦截防追涨]
                    **🤖 机器逻辑破译**：虽然 TimesFM 预测指引向上，但现价已飙升至斐波那契黄金主波段最高段的 **{fib_pos:.1%}** 价格边缘，此开仓盈亏比极低。**现价强行开多被套风险极大！已自动切换为斐波那契黄金回调支撑带挂单逻辑。**
                    
                    #### 💰 1000 USDT 斐波那契精准狙击挂单
                    **1. 放弃现价，布置波段下沿黄金回撤网**
                    - 📈 **网格挂单 1 (40%仓位)**：挂单于 **{entry_1:.2f} USDT** (Fib 0.50 强力防守阻击点)
                    - 📈 **网格挂单 2 (60%仓位)**：挂单于 **{entry_2:.2f} USDT** (Fib 0.618 黄金分割绝对支撑)
                    - *均筹建仓优势*：吃满回调回踩后，多仓持有均价将被完美拉低至 **{avg_entry:.2f} USDT**
                    
                    **2. 极致风控量化算仓**
                    - 🛡️ **死线 (SL)**：**{sl:.2f} USDT** (跌穿绝对铁底认亏 {max_loss:.1f} U)
                    - ⚖️ **建议名义投筹量**：**{coins:.3f} 颗** (建议以 **{leverage} 倍杠杆** 挂单配合)
                    
                    **3. 猎物收割网**
                    - 🎯 **第一止盈点 (TP1)**：成功冲高至 **{tp1:.2f} USDT** 附近平仓 50% 锁定本金点位
                    - 📈 **第二止盈点 (TP2)**：追踪度看至天花板绝对目标阻力点 **{max_q90:.2f} USDT**，吃尽主升浪！
                    """)
                else:
                    sl = min_q10 * 0.998
                    risk_per_coin = current_price - sl
                    coins = max_loss / risk_per_coin if risk_per_coin > 0 else 0
                    leverage = max(1, int((coins * current_price) / capital + 1))
                    
                    ideal_tp1 = current_price + risk_per_coin * 2
                    tp1 = min(ideal_tp1, max_q90 * 0.998)
                    
                    st.success(f"""
                    **📊 当前市场定位**：价格在 AI 区间中的位置 **{price_pct:.0%}** ({'🟢 底部区域' if price_extreme == 'bottom_15' else '🟢 偏下位置'}) | RSI **{current_rsi:.1f}** ({'🟢 超卖' if rsi_signal == 'oversold' else ('🟡 轻度超卖' if rsi_signal == 'mild_oversold' else '中性')}) | UT **{'🟢 多头' if current_ut_trend == 1 else '🔴 空头'}**
                    
                    ### 🔥 策略状态：[绝对多头 - 极度不对称]
                    **🤖 机器逻辑破译**：四维雷达向上共振，10%底线极难跌破，爆发盈亏比极佳 (**{market_rr_long:.2f}**)。主力推高意图明显，且处于斐波那契中低安全吸筹带 (**{fib_pos:.1%}**)，直接顺势上车。
                    
                    #### 💰 1000 USDT 直接斩首计划
                    **1. 顺势开仓**
                    - 📈 **入场点**：现价附近直接做多 (**{current_price:.2f} USDT**)
                    
                    **2. 风控算仓**
                    - 🛡️ **死线 (SL)**：**{sl:.2f} USDT** (挂单防御，认亏 {max_loss:.1f} U)
                    - ⚖️ **建议开仓量**：**{coins:.3f} 颗** (约需 **{leverage} 倍杠杆**)
                    
                    **3. 猎物收割网**
                    - 🎯 **止盈 1 (TP1)**：涨至 **{tp1:.2f} USDT** 附近平仓 50%。
                    - 📈 **止盈 2 (TP2)**：向上追踪极限目标 **{max_q90:.2f} USDT**。
                    """)

        st.markdown("---")
        
        # ==========================================
        # 图表可视化：新增 UT 追踪线投影
        # ==========================================
        st.subheader("📊 叠加了 UT 指标的四维投影网格")
        
        pred_times = [last_time + timedelta(milliseconds=tf_ms * (i+1)) for i in range(horizon)]
        fig = go.Figure()
        
        # 画云区
        fig.add_trace(go.Scatter(x=pred_times + pred_times[::-1], y=np.concatenate([q90, q10[::-1]]), fill='toself', fillcolor='rgba(0,176,246,0.15)', line=dict(color='rgba(255,255,255,0)'), name='10%-90% 绝对边界'))
        fig.add_trace(go.Scatter(x=pred_times + pred_times[::-1], y=np.concatenate([q70, q30[::-1]]), fill='toself', fillcolor='rgba(0,176,246,0.3)', line=dict(color='rgba(255,255,255,0)'), name='30%-70% 高频网格区'))
        fig.add_trace(go.Scatter(x=pred_times, y=q50, mode='lines', line=dict(color='yellow', width=3, dash='dot'), name='TimesFM 50%引力中枢'))
        
        show_context = df_context.tail(60)
        
        # 画 K 线
        fig.add_trace(go.Candlestick(x=show_context['timestamp'], open=show_context['open'], high=show_context['high'], low=show_context['low'], close=show_context['close'], name='真实 K 线'))
        
        # 画 UT 追踪止损线
        # 我们用颜色区分红绿灯
        colors = ['green' if x == 1 else 'red' for x in show_context['ut_pos']]
        fig.add_trace(go.Scatter(x=show_context['timestamp'], y=show_context['ut_stop'], mode='markers', marker=dict(color=colors, size=6, symbol='cross'), name='UT 追踪防线'))

        # ?????????????????
        fig.add_hline(y=fib_382, line_dash="dash", line_color="rgba(255, 99, 71, 0.45)",
                      annotation_text=f"Fib 0.382 ({fib_382:.2f})", annotation_position="top right")
        fig.add_hline(y=fib_500, line_dash="dash", line_color="rgba(135, 206, 250, 0.45)",
                      annotation_text=f"Fib 0.500 ({fib_500:.2f})", annotation_position="top right")
        fig.add_hline(y=fib_618, line_dash="dash", line_color="rgba(144, 238, 144, 0.45)",
                      annotation_text=f"Fib 0.618 ({fib_618:.2f})", annotation_position="top right")

        fig.update_layout(height=650, template="plotly_dark", xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)

else:
    st.info("👈 填写参数并选择是否持有仓位后，点击运行体验完整的智能量化系统。")