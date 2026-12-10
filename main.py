import time
import cv2
from brainflow.board_shim import BoardIds
from modules.eeg_sensor import EEGSensor
from modules.path_generator import SPathGenerator
from modules.art_canvas import BrainArtCanvas

def main():
    # --- 設定 ---
    WIDTH, HEIGHT = 800, 800
    TOTAL_STEPS = 400       # S字の分割数
    STEP_INTERVAL = 0.05    # 描画間隔（秒）
    USE_DEMO_MODE = True    # 実機を使う場合は False に変更

    # 各モジュールの初期化
    sensor = EEGSensor(board_id=BoardIds.SYNTHETIC_BOARD.value, use_demo=USE_DEMO_MODE)
    path_gen = SPathGenerator(width=WIDTH, height=HEIGHT, margin=130)
    canvas = BrainArtCanvas(width=WIDTH, height=HEIGHT)

    # S字の一筆書きルートを生成
    s_path_points = path_gen.generate_s_curve_points(total_steps=TOTAL_STEPS)

    try:
        sensor.start()
        canvas.show()
        print("=== 脳波アートシステム起動 ===")
        
        # 1回目の測定：ベースライン取得
        sensor.record_baseline(duration=8)
        
        print("\n🖌️ 3秒後にペインティングを開始します。感情や集中力を変化させてみてください！")
        time.sleep(3)

        # 2回目の測定：S字ルートに沿って一筆書き
        for i, pt in enumerate(s_path_points):
            state = sensor.get_current_state()
            
            if state is not None:
                canvas.draw_step(pt, state)
                blink_mark = "★STAMP!" if state["is_blink"] else ""
                print(f"\r進捗: {i+1}/{TOTAL_STEPS} | ベースライン乖離度: {state['deviation']:.2f} {blink_mark:<10}", end="")

            key = canvas.show()
            if key == 27: # ESCキーで中断
                print("\n中断されました。")
                break

            time.sleep(STEP_INTERVAL)

        print("\n\n✨ 一筆書きが完成しました！ウィンドウ上で何かキーを押すと保存して終了します。")
        canvas.save("my_brain_art.png")
        cv2.waitKey(0)

    finally:
        sensor.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()