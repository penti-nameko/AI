# AI

AIを作ろう。

## 目的

人に近い会話を目指す AI を「いきなり巨大 LLM として一から作る」のではなく、まずは小さく検証できる Python パイプラインとして実装しています。

このリポジトリの `character_ai_trainer.py` は次の流れを提供します。

1. キャラクター名・人格特徴をもとに Web から候補文を収集する
2. 会話らしい文を抽出する
3. 特徴語や口調ヒューリスティックで候補をスコアリングする
4. レビュー済み候補から軽量な検索型対話モデルを学習する
5. 入力に近い学習済み発話を返して対話する

> 注意: 人間級の AI モデルを完全に一から作るには、大規模データ、GPU クラスタ、評価基盤、安全対策が必要です。このコードはプロトタイプ用の最小構成です。

## Colab で次にやること

スクリーンショットでは `--character [YOUR_CHARACTER_NAME]` のまま実行しているため、検索語がプレースホルダーになって候補が 0 件になっています。まずは下の順番で動かしてください。

### 1. 手書きの例文で必ず 1 回動かす

Web 収集は検索結果や `robots.txt` の影響で 0 件になることがあります。最初は自分で「このキャラなら言いそう」な短い例文を 5〜20 個入れて、学習・対話の流れを確認します。

```bash
python character_ai_trainer.py seed \
  --trait "明るい" \
  --trait "少し皮肉" \
  --line "やあ、今日も世界は雑だけど、君の準備は悪くないね。" \
  --line "まずは小さく試そう。天才っぽく見える人ほど、最初は地味に動くものだよ。" \
  --line "大丈夫、失敗してもログが残る。ログは裏切らないからね。" \
  --out data/candidates.json
```

### 2. 学習する

```bash
python character_ai_trainer.py train \
  --input data/candidates.json \
  --min-score 0.0 \
  --model models/dialogue.json
```

### 3. 対話する

```bash
python character_ai_trainer.py chat \
  --model models/dialogue.json \
  "今日は何から始めればいい？"
```

### 4. Web 収集を試す

`[YOUR_CHARACTER_NAME]` ではなく、具体的な人格説明を入れてください。

```bash
python character_ai_trainer.py collect \
  --character "明るくて少し皮肉屋の案内役" \
  --trait "明るい" \
  --trait "皮肉" \
  --limit 30 \
  --out data/web_candidates.json
```

候補が 0 件でも異常とは限りません。その場合は、手書き例文を増やす、検索語を具体化する、許諾済みデータセットや公式 API を使う、という順番で進めてください。

## セットアップ

このベースラインは Python 標準ライブラリだけで動きます。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Colab では `/content/AI` にいる状態なら、仮想環境なしでそのまま `python character_ai_trainer.py ...` を実行できます。

## 使い方

### 候補文を収集する

```bash
python character_ai_trainer.py collect \
  --character "明るくて少し皮肉屋の案内役" \
  --trait "明るい" \
  --trait "皮肉" \
  --limit 30 \
  --out data/candidates.json
```

収集時は `robots.txt` を確認し、取得できないページはスキップします。実運用では、利用規約に合う検索 API や許諾済みデータを使ってください。

### 候補を人間がレビューする

`data/candidates.json` を開き、著作権・個人情報・品質に問題がある行を削除または修正してください。

### 学習する

```bash
python character_ai_trainer.py train \
  --input data/candidates.json \
  --min-score 0.3 \
  --model models/dialogue.json
```

### 対話する

```bash
python character_ai_trainer.py chat \
  --model models/dialogue.json \
  "今日は何をすればいい？"
```

## 次に拡張するなら

- 収集元を許諾済みデータセットや公式 API に限定する
- 収集後に重複除去、NG ワード除去、個人情報除去を追加する
- 検索型モデルの後段に小型生成モデルを接続する
- LoRA / QLoRA で既存のオープンウェイトモデルを微調整する
- 自動評価だけでなく、人間による会話品質評価を保存する
