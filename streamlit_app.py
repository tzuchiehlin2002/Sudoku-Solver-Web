import streamlit as st
import cv2
import numpy as np
import torch
from torchvision import transforms
from model import SudokuCNN
from solver import solve_sudoku
from image_utils import get_sudoku_grid, split_cells

# 設定網頁標題與圖示
st.set_page_config(page_title="AI 數獨解題器", page_icon="🧩")

st.title("🧩 AI 數獨解題器")
st.markdown("上傳手機截圖或直接拍照，AI 將為你自動解題！")

# 載入模型 (使用緩存避免重複載入)
@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = SudokuCNN()
    # 確保 model.pth 檔案在同一個目錄下
    model.load_state_dict(torch.load("model.pth", map_location=device))
    model.eval()
    return model, device

model, device = load_model()

# 定義影像轉換
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 檔案上傳器 (支援 iPhone 相機拍照)
uploaded_file = st.file_uploader("選擇圖片", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 讀取圖片
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    st.image(img, channels="BGR", caption="已上傳的圖片", use_column_width=True)

    if st.button("🪄 開始解題"):
        with st.spinner('AI 辨識中...'):
            # 1. 影像預處理
            grid_img = get_sudoku_grid(img)
            if grid_img is None:
                st.error("無法偵測到數獨方框，請確保截圖清晰且背景單純。")
            else:
                cells = split_cells(grid_img)

                # 2. CNN 辨識
                board = []
                row = []
                for cell in cells:
                    cell_tensor = transform(cell).unsqueeze(0).to(device)
                    with torch.no_grad():
                        output = model(cell_tensor)
                        pred = torch.argmax(output, dim=1).item()
                    row.append(pred)
                    if len(row) == 9:
                        board.append(row)
                        row = []

                # 3. 顯示辨識結果與解題
                st.subheader("辨識結果")
                st.code("\n".join([" ".join([str(n) if n!=0 else "." for n in r]) for r in board]))

                # 4. 解題邏輯
                if solve_sudoku(board):
                    st.subheader("✅ 解題完成！")
                    # 使用 HTML 表格美化顯示
                    res_html = "<table style='border-collapse: collapse; font-family: monospace; font-size: 20px;'>"
                    for r in board:
                        res_html += "<tr>"
                        for c in r:
                            res_html += f"<td style='border: 1px solid gray; padding: 10px; width: 40px; text-align: center;'>{c}</td>"
                        res_html += "</tr>"
                    res_html += "</table>"
                    st.markdown(res_html, unsafe_allow_html=True)
                else:
                    st.error("此題無解，可能是辨識過程中出現誤差。")