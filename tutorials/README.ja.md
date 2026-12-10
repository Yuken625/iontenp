# Tutorials

3 本の notebook で、iontenp でできることを順に追います。それぞれの隣に、同じ code を持つ日本語版
（`*.ja.ipynb`）があります。英語版の README は [README.md](./README.md) です。英語版と食い違う場合は
英語版を正とします。

1. [衝撃波で加熱されたプラズマの時間発展](./01_evolution.ja.ipynb)：`prepare_evolution_from_shock(...)` で
   衝撃波直後のプラズマを用意し、`evolve(...)` で時間発展を解いて、温度と電離状態を電離年齢に対して描きます。
2. [snapshot スペクトルの合成](./02_snapshot_spectrum.ja.ipynb)：時間発展したプラズマの、ある電離年齢での
   光学的に薄いスペクトルです。
3. [XSPEC table model の作成](./03_table_model.ja.ipynb)：衝撃波の速さと電離年齢を軸にした
   輝線と連続成分の table と、XSPEC での読み込み方です。

## 実行する前に

[インストールの手順](../docs/getting-started/installation.md) に従ってください。AtomDB 3.1.3 の原子データの
準備も含みます。notebook は repository root から、`iontenp-env` 環境で実行してください。原子データが
準備されていない場合は、計算を行う最初の cell が、実行すべき `iontenp atomic-data prepare` の
コマンドを示すエラーで止まります。

## tutorial のあとに

- [user guide](../docs/user-guide/evolution.md) では、tutorial で扱わない設定を説明しています。温度から
  始める方法、組成の倍率、物理と solver の選択肢、結果のキャッシュです。
- [物理と数値の文書](../docs/physics-numerics/state-units-tau.md) では、モデル、状態量、単位を説明しています。
- 研究に使う前に、[検証の状況と限界](../docs/reference/validation-status.md) を読んでください。tutorial は
  計算例であり、その grid や設定は収束の確認や本番用の既定値ではありません。
