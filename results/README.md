# 結果目錄

- controlled_comparison：目前正式對照，四組線性消融、多種子 MLP 與學習曲線。執行 make models（先 make train）。僅評估 validation。
- holdout80：前期 L2 普通五折分析，亦保存所有方法沿用的群組切分。
- nested_main：前期 L2 巢狀5×3分析，不能代表新 MLP 的外層評估。
- final_comparison：僅固定原 L2 的歷史測試重評；非新模型測試結果。

模型二進位不提交；重現需先訓練。指標、折數指派、機率、CV 搜尋紀錄、圖表皆可查閱。舊比較版本保留於 Git 歷史，不混用目前結果。
