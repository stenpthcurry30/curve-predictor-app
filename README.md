# 📈 AdaptiveResCNN 曲线预测系统

基于深度学习的成形工艺曲线预测与进给过程模拟系统。

## 功能

- **曲线预测**：输入 Feed Distance 和 Supplement Pressure，实时预测 55 点 X(Y) 曲线
- **锚点调整**：自动预测 + 手动微调 6 个锚点位置
- **进给模拟**：动画展示曲线随进给距离从 0 到目标值的变化过程
- **数据导出**：CSV 下载预测结果

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 技术栈

- **模型**: AdaptiveResCNN (PyTorch, 515K 参数)
- **前端**: Streamlit + Plotly
- **推理**: CPU, 单次 < 2ms
