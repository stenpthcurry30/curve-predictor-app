# -*- coding: utf-8 -*-
"""
AdaptiveResCNN 曲线预测系统 v2
===============================
Page 1: 曲线预测 — 输入工况参数，预测并可视化 X(Y) 曲线
Page 2: 进给模拟动画 — 输入压力和目标进给距离，动画展示曲线随进给变化
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import plotly.graph_objects as go
import pandas as pd
import os
import time

# ============================================
# 页面配置
# ============================================
st.set_page_config(
    page_title="曲线预测系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# 常量
# ============================================
TOTAL_POINTS = 55
INPUT_INDICES = [0, 10, 20, 30, 40, 50]
TARGET_INDICES = np.delete(np.arange(TOTAL_POINTS), INPUT_INDICES)
# 固定 Y 坐标 (与训练/评估一致)
Y_COORDS = np.arange(TOTAL_POINTS, dtype=float)

# ============================================
# 模型定义
# ============================================
class AdaptiveResCNN(nn.Module):
    def __init__(self, ctx_dim, conv_out_channels, hidden_dim, num_conv_layers, dropout):
        super().__init__()
        self.ctx_br = nn.Sequential(
            nn.Linear(2, ctx_dim), nn.SiLU(),
            nn.Linear(ctx_dim, ctx_dim), nn.SiLU()
        )
        self.anc_conv_init = nn.Sequential(
            nn.Conv1d(1, conv_out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_out_channels), nn.SiLU()
        )
        conv_layers = []
        for _ in range(num_conv_layers):
            conv_layers.extend([
                nn.Conv1d(conv_out_channels, conv_out_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(conv_out_channels), nn.SiLU()
            ])
        self.conv_stack = nn.Sequential(*conv_layers)
        fusion_input_dim = ctx_dim + conv_out_channels * 11
        self.fusion = nn.Linear(fusion_input_dim, hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 49)
        )
        self.smoothness_gate = nn.Sequential(
            nn.Linear(2, 16), nn.Tanh(),
            nn.Linear(16, 1), nn.Sigmoid()
        )

    def forward(self, ctx, anc):
        f_ctx = self.ctx_br(ctx)
        f_anc = self.anc_conv_init(anc.unsqueeze(1))
        f_anc = self.conv_stack(f_anc)
        f_anc = f_anc.view(f_anc.size(0), -1)
        combined = torch.cat([f_ctx, f_anc], dim=1)
        x = self.fusion(combined)
        pred = self.decoder(x)
        lambda_smooth = self.smoothness_gate(ctx)
        return pred, lambda_smooth


# ============================================
# 锚点预测器
# ============================================
class AnchorPredictor:
    """基于训练数据统计的启发式锚点预测器"""
    def __init__(self, s_ctx, s_anc):
        self.ctx_mean = s_ctx.mean_
        self.ctx_scale = s_ctx.scale_
        self.anc_mean = s_anc.mean_[:6]
        self.anc_std = s_anc.scale_[:6]

    def predict(self, feed, sp):
        feed_z = (feed - self.ctx_mean[0]) / self.ctx_scale[0]
        sp_z = (sp - self.ctx_mean[1]) / self.ctx_scale[1]
        sensitivity = np.array([0.8, 0.6, 0.5, 0.4, 0.3, 0.0])
        feed_effect = feed_z * self.anc_std * sensitivity
        sp_sensitivity = np.array([0.2, 0.15, 0.1, 0.1, 0.05, 0.0])
        sp_effect = sp_z * self.anc_std * sp_sensitivity
        return self.anc_mean + feed_effect + sp_effect


# ============================================
# 加载模型
# ============================================
@st.cache_resource
def load_model(pth_path):
    checkpoint = torch.load(pth_path, map_location='cpu', weights_only=False)
    bp = checkpoint['best_params']
    model = AdaptiveResCNN(
        ctx_dim=bp['ctx_dim'],
        conv_out_channels=bp['conv_out_channels'],
        hidden_dim=bp['hidden_dim'],
        num_conv_layers=bp['num_conv_layers'],
        dropout=0.1
    )
    model.load_state_dict(checkpoint['state'])
    model.eval()
    s_ctx, s_anc, s_y = checkpoint['scalers']
    predictor = AnchorPredictor(s_ctx, s_anc)
    return model, s_ctx, s_anc, s_y, predictor, bp


@st.cache_data
def load_die_surface(die_path):
    """加载模具表面数据 (可选)"""
    if os.path.exists(die_path):
        die_df = pd.read_csv(die_path)
        return die_df['Y'].values, die_df['X'].values
    return None, None


def run_inference(model, s_ctx, s_anc, s_y, feed, sp, anchors_6):
    """执行推理，返回完整 55 点 X 坐标"""
    diffs = np.diff(anchors_6)
    anc_feat = np.concatenate([anchors_6, diffs]).reshape(1, -1)
    ctx_raw = np.array([[feed, sp]])
    ctx_scaled = s_ctx.transform(ctx_raw)
    anc_scaled = s_anc.transform(anc_feat)
    ctx_t = torch.tensor(ctx_scaled, dtype=torch.float32)
    anc_t = torch.tensor(anc_scaled, dtype=torch.float32)

    with torch.no_grad():
        pred_scaled, lam = model(ctx_t, anc_t)

    pred_raw = s_y.inverse_transform(pred_scaled.numpy())[0]
    full_x = np.zeros(TOTAL_POINTS)
    full_x[INPUT_INDICES] = anchors_6
    full_x[TARGET_INDICES] = pred_raw
    return full_x, lam.item()


def batch_inference(model, s_ctx, s_anc, s_y, predictor, feed_values, sp):
    """对一组 Feed 值批量推理"""
    curves = []
    for feed in feed_values:
        anchors = predictor.predict(feed, sp)
        full_x, _ = run_inference(model, s_ctx, s_anc, s_y, feed, sp, anchors)
        curves.append(full_x)
    return curves


# ============================================
# Page 1: 曲线预测
# ============================================
def page_prediction(model, s_ctx, s_anc, s_y, predictor, bp):
    st.markdown("""
    <h2 style='margin-bottom: 0;'>📈 曲线预测</h2>
    <p style='color: #888; font-size: 14px; margin-top: 4px;'>
        输入工况参数 → 预测完整 X(Y) 曲线 | 支持手动微调锚点
    </p>
    """, unsafe_allow_html=True)
    st.divider()

    # 加载模具数据
    die_y, die_x = load_die_surface("die.csv")

    # --- 侧边栏参数 ---
    with st.sidebar:
        st.header("⚙️ 工况参数")
        feed_min = max(0.5, float(s_ctx.mean_[0] - 2.5 * s_ctx.scale_[0]))
        feed_max = float(s_ctx.mean_[0] + 2.5 * s_ctx.scale_[0])
        sp_min = max(0.5, float(s_ctx.mean_[1] - 2.5 * s_ctx.scale_[1]))
        sp_max = float(s_ctx.mean_[1] + 2.5 * s_ctx.scale_[1])

        feed = st.slider("Feed Distance (mm)", round(feed_min, 1), round(feed_max, 1),
                          round(float(s_ctx.mean_[0]), 1), 0.5)
        sp = st.slider("Supplement Pressure (MPa)", round(sp_min, 1), round(sp_max, 1),
                        round(float(s_ctx.mean_[1]), 1), 0.1)

    # --- 锚点 ---
    auto_anchors = predictor.predict(feed, sp)
    col_anc, col_curve = st.columns([2, 3])

    with col_anc:
        st.subheader("🔧 锚点调整")
        mode = st.radio("锚点模式", ["自动预测", "手动微调"], horizontal=True)
        y_labels = [f"Y={Y_COORDS[i]:.0f}" for i in INPUT_INDICES]

        if mode == "自动预测":
            anchors = auto_anchors.copy()
            st.info("锚点由预测器根据当前工况自动生成", icon="🤖")
            st.dataframe({"位置": y_labels, "X 坐标": [f"{v:.4f}" for v in anchors]},
                         use_container_width=True, hide_index=True)
        else:
            st.info("拖动滑杆微调各锚点的 X 坐标", icon="✏️")
            anchors = np.zeros(6)
            for i in range(6):
                mean_val = float(auto_anchors[i])
                std_val = float(s_anc.scale_[i])
                lo, hi = mean_val - 3 * std_val, mean_val + 3 * std_val
                anchors[i] = st.slider(
                    f"{y_labels[i]} 的 X",
                    round(lo, 2), round(hi, 2), round(mean_val, 4), 0.01,
                    key=f"anc_{i}"
                )

    # --- 推理 ---
    full_x, lam_val = run_inference(model, s_ctx, s_anc, s_y, feed, sp, anchors)

    with col_curve:
        st.subheader("📈 预测曲线")

        fig = go.Figure()

        # 模具表面 (如果有)
        if die_y is not None:
            fig.add_trace(go.Scatter(
                x=die_y, y=die_x,
                mode='lines', name='Die Surface',
                line=dict(color='rgba(0,0,0,0.25)', width=1.5),
            ))

        # 预测曲线: 横轴 Y，纵轴 X
        fig.add_trace(go.Scatter(
            x=Y_COORDS, y=full_x,
            mode='lines', name='预测曲线',
            line=dict(color='#E24B4A', width=2.5, dash='dash'),
            hovertemplate='Y=%{x:.0f}<br>X=%{y:.4f} mm<extra></extra>'
        ))

        # 锚点
        anc_y = Y_COORDS[INPUT_INDICES]
        fig.add_trace(go.Scatter(
            x=anc_y, y=anchors,
            mode='markers', name='锚点',
            marker=dict(color='#1D9E75', size=10, symbol='diamond',
                        line=dict(color='white', width=1.5)),
            hovertemplate='Y=%{x:.0f}<br>X=%{y:.4f} mm<br>锚点<extra></extra>'
        ))

        fig.update_layout(
            xaxis_title="Y (mm)",
            yaxis_title="X (mm)",
            yaxis=dict(range=[31.5, 45.0]),
            height=480,
            margin=dict(l=20, r=20, t=30, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="closest",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    # --- 统计 ---
    st.divider()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("曲线极差", f"{full_x.max() - full_x.min():.4f} mm")
    c2.metric("X 最小值", f"{full_x.min():.4f} mm")
    c3.metric("X 最大值", f"{full_x.max():.4f} mm")
    c4.metric("λ_smooth", f"{lam_val:.6f}")
    c5.metric("Feed / SP", f"{feed:.1f} / {sp:.1f}")

    # --- 数据表 ---
    with st.expander("📋 查看完整数据"):
        df = pd.DataFrame({
            "Y": Y_COORDS,
            "X (mm)": [f"{v:.6f}" for v in full_x],
            "类型": ["🟢 锚点" if i in INPUT_INDICES else "🔴 预测" for i in range(55)]
        })
        st.dataframe(df, use_container_width=True, hide_index=True, height=350)
        csv = pd.DataFrame({"Y": Y_COORDS, "X": full_x}).to_csv(index=False)
        st.download_button("⬇️ 导出 CSV", csv,
                           file_name=f"curve_F{feed}_SP{sp}.csv", mime="text/csv")


# ============================================
# Page 2: 进给模拟动画
# ============================================
def page_animation(model, s_ctx, s_anc, s_y, predictor, bp):
    st.markdown("""
    <h2 style='margin-bottom: 0;'>🎬 进给过程模拟</h2>
    <p style='color: #888; font-size: 14px; margin-top: 4px;'>
        输入压力和目标进给距离 → 动画展示曲线随进给距离从 0 到目标值的变化过程
    </p>
    """, unsafe_allow_html=True)
    st.divider()

    die_y, die_x = load_die_surface("die.csv")

    # --- 参数输入 ---
    with st.sidebar:
        st.header("🎬 动画参数")
        sp_min = max(0.5, float(s_ctx.mean_[1] - 2.5 * s_ctx.scale_[1]))
        sp_max = float(s_ctx.mean_[1] + 2.5 * s_ctx.scale_[1])
        sp = st.slider("Supplement Pressure (MPa)",
                        round(sp_min, 1), round(sp_max, 1),
                        round(float(s_ctx.mean_[1]), 1), 0.1,
                        key="anim_sp")

        feed_max_val = float(s_ctx.mean_[0] + 2.5 * s_ctx.scale_[0])
        target_feed = st.slider("目标 Feed Distance (mm)",
                                min_value=1.0, max_value=round(feed_max_val, 1),
                                value=round(float(s_ctx.mean_[0]), 1),
                                step=0.5, key="anim_feed")

        n_frames = st.slider("动画帧数", min_value=10, max_value=60,
                              value=30, step=5, key="anim_frames")

        speed = st.select_slider("播放速度",
                                  options=["慢", "中", "快"],
                                  value="中", key="anim_speed")
        delay_map = {"慢": 0.15, "中": 0.08, "快": 0.03}
        delay = delay_map[speed]

    # --- 预计算所有帧 ---
    feed_values = np.linspace(0.5, target_feed, n_frames)

    col_ctrl, col_info = st.columns([3, 2])

    with col_info:
        st.subheader("📊 参数设定")
        st.markdown(f"""
        | 参数 | 值 |
        |---|---|
        | **Supplement Pressure** | {sp:.1f} MPa |
        | **目标 Feed Distance** | {target_feed:.1f} mm |
        | **动画帧数** | {n_frames} |
        | **Feed 范围** | 0.5 → {target_feed:.1f} mm |
        | **Feed 步长** | {(target_feed - 0.5) / (n_frames - 1):.2f} mm |
        """)

        # 预计算极差变化
        st.subheader("📈 极差随进给变化")
        all_curves = batch_inference(model, s_ctx, s_anc, s_y, predictor, feed_values, sp)
        ranges = [c.max() - c.min() for c in all_curves]

        range_fig = go.Figure()
        range_fig.add_trace(go.Scatter(
            x=feed_values, y=ranges,
            mode='lines+markers',
            line=dict(color='#534AB7', width=2),
            marker=dict(size=4, color='#534AB7'),
            hovertemplate='Feed=%{x:.1f} mm<br>极差=%{y:.3f} mm<extra></extra>'
        ))
        range_fig.update_layout(
            xaxis_title="Feed Distance (mm)",
            yaxis_title="曲线极差 (mm)",
            height=280,
            margin=dict(l=20, r=20, t=10, b=40),
            template="plotly_white"
        )
        st.plotly_chart(range_fig, use_container_width=True)

    with col_ctrl:
        st.subheader("🎬 进给过程动画")

        # 启动按钮
        start_btn = st.button("▶️ 开始播放", use_container_width=True, type="primary")

        # 动画区域
        chart_placeholder = st.empty()
        info_placeholder = st.empty()
        progress_bar = st.progress(0)

        if start_btn:
            for frame_idx, (feed_val, curve) in enumerate(zip(feed_values, all_curves)):
                progress = (frame_idx + 1) / n_frames

                fig = go.Figure()

                # 模具表面
                if die_y is not None:
                    fig.add_trace(go.Scatter(
                        x=die_y, y=die_x,
                        mode='lines', name='Die Surface',
                        line=dict(color='rgba(0,0,0,0.2)', width=1.5),
                        showlegend=(frame_idx == 0)
                    ))

                # 初始状态 (Feed ≈ 0 的曲线) 作为参考
                fig.add_trace(go.Scatter(
                    x=Y_COORDS, y=all_curves[0],
                    mode='lines', name='初始状态',
                    line=dict(color='#aaaaaa', width=1.5, dash='dot'),
                ))

                # 当前曲线
                fig.add_trace(go.Scatter(
                    x=Y_COORDS, y=curve,
                    mode='lines', name=f'Feed={feed_val:.1f} mm',
                    line=dict(color='#E24B4A', width=3),
                ))

                # 当前锚点
                anc = predictor.predict(feed_val, sp)
                fig.add_trace(go.Scatter(
                    x=Y_COORDS[INPUT_INDICES], y=anc,
                    mode='markers', name='锚点',
                    marker=dict(color='#1D9E75', size=8, symbol='diamond',
                                line=dict(color='white', width=1)),
                    showlegend=(frame_idx == 0)
                ))

                # 标注当前 Feed
                fig.add_annotation(
                    x=0.98, y=0.98, xref="paper", yref="paper",
                    text=f"Feed: {feed_val:.1f} mm",
                    showarrow=False,
                    font=dict(size=20, color='#E24B4A'),
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#E24B4A", borderwidth=1, borderpad=6,
                    xanchor="right", yanchor="top"
                )

                fig.update_layout(
                    xaxis_title="Y (mm)",
                    yaxis_title="X (mm)",
                    yaxis=dict(range=[31.0, 46.0]),
                    height=450,
                    margin=dict(l=20, r=20, t=30, b=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                xanchor="right", x=1),
                    template="plotly_white"
                )

                chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"frame_{frame_idx}")

                info_placeholder.markdown(
                    f"**帧 {frame_idx + 1}/{n_frames}** | "
                    f"Feed: {feed_val:.1f} mm | "
                    f"极差: {curve.max() - curve.min():.3f} mm | "
                    f"X 范围: [{curve.min():.2f}, {curve.max():.2f}]"
                )

                progress_bar.progress(progress)
                time.sleep(delay)

            st.success(f"播放完成！从 Feed=0.5 mm 到 Feed={target_feed:.1f} mm 的进给过程模拟结束。")

        else:
            # 默认显示目标 Feed 的静态曲线
            final_curve = all_curves[-1]
            fig = go.Figure()

            if die_y is not None:
                fig.add_trace(go.Scatter(
                    x=die_y, y=die_x,
                    mode='lines', name='Die Surface',
                    line=dict(color='rgba(0,0,0,0.2)', width=1.5),
                ))

            fig.add_trace(go.Scatter(
                x=Y_COORDS, y=all_curves[0],
                mode='lines', name='初始状态 (Feed≈0)',
                line=dict(color='#aaaaaa', width=1.5, dash='dot'),
            ))
            fig.add_trace(go.Scatter(
                x=Y_COORDS, y=final_curve,
                mode='lines', name=f'目标 (Feed={target_feed:.1f})',
                line=dict(color='#E24B4A', width=2.5, dash='dash'),
            ))

            anc_final = predictor.predict(target_feed, sp)
            fig.add_trace(go.Scatter(
                x=Y_COORDS[INPUT_INDICES], y=anc_final,
                mode='markers', name='锚点',
                marker=dict(color='#1D9E75', size=10, symbol='diamond',
                            line=dict(color='white', width=1.5)),
            ))

            fig.update_layout(
                xaxis_title="Y (mm)",
                yaxis_title="X (mm)",
                yaxis=dict(range=[31.0, 46.0]),
                height=450,
                margin=dict(l=20, r=20, t=30, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02,
                            xanchor="right", x=1),
                template="plotly_white"
            )
            chart_placeholder.plotly_chart(fig, use_container_width=True)
            info_placeholder.markdown(
                f"点击 **▶️ 开始播放** 观看从 Feed=0.5 到 Feed={target_feed:.1f} mm 的进给过程动画"
            )


# ============================================
# 主入口
# ============================================
def main():
    MODEL_PATH = "cnn_best_model_v6.pth"
    if not os.path.exists(MODEL_PATH):
        st.error(f"找不到模型文件 `{MODEL_PATH}`，请将其放在应用目录下。")
        st.stop()

    model, s_ctx, s_anc, s_y, predictor, bp = load_model(MODEL_PATH)

    # --- 侧边栏顶部：页面切换 ---
    with st.sidebar:
        st.markdown("## 🧭 导航")
        page = st.radio("选择页面", ["📈 曲线预测", "🎬 进给模拟"],
                         label_visibility="collapsed")
        st.divider()

        # 模型信息
        st.caption("**模型信息**")
        st.caption(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
        st.caption(f"结构: ctx={bp['ctx_dim']}, h={bp['hidden_dim']}, "
                   f"ch={bp['conv_out_channels']}, L={bp['num_conv_layers']}")

    if page == "📈 曲线预测":
        page_prediction(model, s_ctx, s_anc, s_y, predictor, bp)
    else:
        page_animation(model, s_ctx, s_anc, s_y, predictor, bp)


if __name__ == "__main__":
    main()
