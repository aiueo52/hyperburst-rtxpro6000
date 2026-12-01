<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# Qwen3.8-Flash-Next を RTX PRO 6000 Blackwell Max-Q 1 枚で速く動かした記録

[English README](README.md)

AI の言語モデル **Qwen3.8-Flash-Next**(NVFP4 という 4 ビット形式の版)を、
**NVIDIA RTX PRO 6000 Blackwell Max-Q(メモリ 96 GB、消費電力 300〜325 W の省電力版)1 枚**で速く動かした方法と、
うまくいかなかったことの記録です。
変更のパッチ列、FlashInfer への変更、起動スクリプト、計測用ツール、文章を除いた計測結果、作業の記録を含みます。
動かすコードは、フォーク [aiueo52/sglang-rtxpro6000](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) の `flash-next-fast` ブランチにあります。

## 今の状態(2026-11-30)

| 何 | 場所 | 状態 |
|---|---|---|
| **動かせるコード** | フォークの `flash-next-fast` ブランチ、最新のコミット [`7fc255d`](https://github.com/aiueo52/sglang-rtxpro6000/commit/7fc255d6592021900e0b0f6aec18b5ee54cc70f8)(2026-12-01) | 2026-10-27 のリリースに、下の変更を足したもの。手元の本番の版の起動と生成の変更も入りました。2026-10-27 のあと、新しい全体のリリースはありません。 |
| **公開の MTP ヘッド H4**(新しい) | Hugging Face の [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) | 公開のデータだけで学習した、差し替えて使える先読み役。チェックポイントの元のヘッドより、1 件で約 1.13 倍。公開のフォークで使えます。 |
| **速い起動と生成** | 手元の本番の版で測定。**2026-11-30 から公開のフォークに入っています**(`0a75869`) | 冷えた起動は約 34〜37 秒(前は約 170 秒)。BetterBench の c=1 の生成は 399 tok/s。この機械に結びついたいくつかの設定はフォークに入れていません。2026-12-01 に測ったフォークそのものは、c=1 の生成が 392〜395 tok/s で手元の版の 2 % 以内、冷えた起動は 34.5 秒、`7fc255d` からは 31.5 秒です([詳しく](docs/ja/updates/2026-11-30.md#フォークそのものの測り2026-12-01))。 |

2026-10-27 のリリースのあとに公開のフォークに入った変更:

- 2026-11-08、束 2: H35a と H38 の起動スクリプトの既定値(`HB_BUNDLE2=1`)と、FlashInfer への H40 の patch。1 枠の測りで約 +3 %。
- 2026-11-10: normal 版は、HiCache のホスト側プールを重みの読み込みの前にピン留めします。
- 2026-11-12: `SGLANG_QSA_RELATIVE_PREFILL`。とても長い入力向けの実験中の設定で、既定は切。
- 2026-11-27: `h4-trims/`。H4 の先読みの繰り返しを軽くする 5 つの任意の patch で、既定は切。
- 2026-11-30: 手元の本番の版の起動と生成の変更(5 つのコミット、[`0a75869`](https://github.com/aiueo52/sglang-rtxpro6000/commit/0a758694db631d9a303d014682eb66f3631e82e2))。起動を速くするスイッチと `h4-trims/` の削り 1〜4 は既定で入。出力が少し変わる既定が 2 つあります([詳しく](docs/ja/updates/2026-11-30.md#公開のフォークに入ったもの))。
- 2026-12-01: hyperpro でも束 2 の先読み側の 2 つの既定値が入ります。手元の版では 2026-11-09 から入っています([`9d2c24f`](https://github.com/aiueo52/sglang-rtxpro6000/commit/9d2c24fd20ca503d9fe82789fd0d54418329563e))。`wa` の起動で、記録用の 2 つの旗を足すのをやめました([`b0d4b85`](https://github.com/aiueo52/sglang-rtxpro6000/commit/b0d4b858acc140da95fc9ae1eb840a9f168e8550))。Python がバイトコードを保存するようになり、フォークの冷えた起動が約 4 秒縮みました([`3affa62`](https://github.com/aiueo52/sglang-rtxpro6000/commit/3affa62c6778b15a1d8f457e21bae32aaaf78aa7))。起動時の準備で GDN の prefill カーネルの checkpoint 付きの型も作り、翻訳済みの GDN カーネルをディスクに残すようにしました。起動後の最初の問いで翻訳のため約 1 秒(カーネルのキャッシュが新しいときは 2.5 秒)待つことがなくなり、冷えた起動も約 2 秒縮みました([`9408911`](https://github.com/aiueo52/sglang-rtxpro6000/commit/94089118b51a5688ae5ffa74777d37bf72852a5a)、[`7fc255d`](https://github.com/aiueo52/sglang-rtxpro6000/commit/7fc255d6592021900e0b0f6aec18b5ee54cc70f8))。

> **土台は [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000) です。**
> そのフォークにある Flash-Next のモデル実装(QSA、ハイパーコネクション、PLE、MTP、メモリプール)は、
> SGLang の未マージのプルリクエスト [#36497](https://github.com/sgl-project/sglang/pull/36497)
> (Qwen 3.8 Flash-Next。Qiaolin-Yu さんと共著者 ch-wan、ispobock、JustinTong0323、samuellees、YAMY1234、
> yhyang201、yizhang2077、zijiexia の各氏)を取り込んで手直ししたもので、GDN の MTP 状態は未マージの
> [#30967](https://github.com/sgl-project/sglang/pull/30967)(RecoverSSM)を元にしています。
> John Pezzulli さんの仕事は、それをこの GPU(SM120)で動かす統合と検証、リカバリ用 CUDA グラフ、
> HiCache/NIXL による保存などです(フォークの `CHANGES.md` と `PROVENANCE.md` を参照)。私たちの仕事は、その上に積んだ 121 個の変更と、FlashInfer という部品への
> 10 個の変更です(9 月の結果に使ったのはそのうち 105 個と 7 個、残りは 2026-10-02 版のもの)。まずそちらのプロジェクトを見て、クレジットしてください。

## 結果

### 最新(2026-11-30)

BetterBench 0.6.0、公開の部品(フォークの公開トークンマップと、チェックポイントの元の MTP ヘッド。H4 ではない)。
各行 1 起動。

| 版の出どころ | 版 | c=1 の生成 tok/s | 4 件同時の合計 tok/s | c=1 の TTFT p50 |
|---|---|---:|---:|---:|
| 手元の本番の版、2026-11-30 ² | `normal` | 399.1 | 733.8 | 94 ms |
| 手元の本番の版、2026-11-30 ² | `hyperpro` ¹ | 399.4 | 709.9 | 91 ms |
| 公開のフォーク、2026-12-01 ³ | `normal` | 391.8 | 734.2 | 93 ms |
| 公開のフォーク、2026-12-01 ³ | `hyperpro` ¹ | 394.8 | 724.2 | 93 ms |
| 公開のフォーク、2026-10-27 のリリース | `normal` | 369.9 | 710.2 | 101 ms |
| 公開のフォーク、2026-10-27 のリリース | `hyperpro` | 342.3 | 693.7 | 103 ms |

¹ この行は `CONC=8` で測りました。2026-11-30 の行だけ画面 ON です。ほかの行は `CONC=4` で、画面 ON の行以外はすべて画面 OFF です。

² この版の起動と生成の変更は 2026-11-30 に公開のフォークに入りました(この機械に結びついたいくつかの設定を除く。[一覧](docs/ja/updates/2026-11-30.md#公開のフォークに入ったもの))。
フォークそのものは ³ の行です。

³ フォークのコミット `0a75869`(normal)と `9d2c24f`(hyperpro)を 2026-12-01 に測りました。hyperpro の測りは、本番の版の測りの
カーネル調整のキャッシュから始めました。32k の読み込みは本番の行と比べて −4 %(normal。フォークでは tactic rows が切)と +1.5 %(hyperpro)
([詳しく](docs/ja/updates/2026-11-30.md#フォークそのものの測り2026-12-01))。

- **公開の MTP ヘッド H4** を元のヘッドと比べると、1 件で 1.13 倍(greedy で 415 と 366 tok/s)、
  4 件・8 件で 1.03〜1.07 倍。私たちの非公開のヘッドとは約 −4 %〜+3 % の差です。これは別の測り
  (normal 版、4 分野、出力の長さを固定)なので、上の表とは比べないでください。
  すべて公開の部品(公開のフォーク + H4)での BetterBench(normal、2026-12-01)では、c=1 の生成が 445.6 tok/s で、
  同じコミットの元のヘッドより +13.7 %、8 種類すべてで速くなりました
  ([詳しく](docs/ja/updates/2026-11-30.md#フォークそのものの測り2026-12-01))。
- **起動**、手元の本番の版: 冷えた起動(重みをページキャッシュから追い出し、カーネルのキャッシュは作成済み)が
  約 170 秒から約 34〜37 秒になりました。公開のフォークは、画面を消して `3affa62` で 34.5 秒、`7fc255d` で 31.5 秒でした。入れたばかりの状態からの最初の起動は、
  カーネルの翻訳を含めて 25.3 分でした([詳しく](docs/ja/updates/2026-11-30.md#起動の時間))。
- **精度**、手元の本番の版: GSM8K 200 問、思考なし、厳しい採点で、normal 108/200(2026-10-27 のリリースは 106)、
  hyperpro 114/200(115)。公開のフォーク: normal は元のヘッドで 108・106・105、H4 で 104・106・106
  (実行ごとのぶれを超える差はなし)、hyperpro は 115。
- 各ビルド 1 起動だけです。数 % の差は実行ごとのぶれとして扱ってください。
- 全部の表と条件: [2026-11-30](docs/ja/updates/2026-11-30.md)。

### ジャンル別の表(公開のフォーク、2026-12-01)

2026-12-01 に公開のフォークを、その公開トークンマップで、2026-10-27 の表と同じ測り方で測りました。
1 件ずつ、greedy、思考あり、画面 OFF。normal の行は起動し直して 3 回、hyperpro の元も 3 回測った平均です(hyperpro の H4 は 1 回)。
「元」はチェックポイントに入っている MTP ヘッド、H4 は私たちの[公開の MTP ヘッド](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4)です。
セルは、クライアント側で測った生成速度の平均 t/s(最小〜最大)で、各ジャンル 8 問です。

| 版、MTP ヘッド | コード編集 | 英語の文章 | 日本語の文章 | エージェント |
|---|---|---|---|---|
| `normal`、H4 | 778 (668–877) | 330 (304–423) | 354 (304–496) | 463 (426–492) |
| `normal`、元 | 655 (580–770) | 297 (284–356) | 323 (281–535) | 398 (355–423) |
| `hyperpro`、H4(1 回) | 927 (725–1140) | 313 (300–327) | 373 (321–450) | 448 (408–479) |
| `hyperpro`、元 | 819 (673–1052) | 291 (275–325) | 360 (291–492) | 422 (363–1038) ‡ |
| `normal`、元、2026-10-27 のリリース | 611 (529–680) | 279 (272–285) | 288 (265–371) | 382 (357–410) |
| `hyperpro`、元、2026-10-27 のリリース | 657 (575–731) | 270 (259–294) | 288 (257–339) | 367 (350–389) |

- 公開の部品と H4 だけで、normal は 4 ジャンルとも 2026-10-27 に非公開のヘッドと非公開の対応表で出した速さと同じかそれ以上です
  (コード編集 778 と 764 tok/s。その非公開のファイルは配布していません)。
  hyperpro は H4 で、2026-10-27 の非公開のヘッドでの測りより 4 ジャンルとも速いです(コード編集 927 と 768 tok/s)。
- 測りの間で、コード編集は最大 6 %、エージェントは最大 3 %(‡ を除く)、文章は最大 14 % 動きました。
  ‡ hyperpro・元の 3 回のうち 2 回目で、エージェントの 1 問が 8,192 トークンをすべて思考に使って答えを出さず、1,038 tok/s でした
  (ほかの 2 回では答えました)。この 1 問を除くと 396 です。
- 当たり数・コミット・注意: [フォークそのものの測り(2026-12-01)](docs/ja/updates/2026-11-30.md#フォークそのものの測り2026-12-01)。
  2026-10-27 の表: [2026-10-27 の計測結果](docs/ja/updates/2026-10-27.md#計測結果)。
- 2026-11-08 の束 2: 1 枠の測りで約 +3%(431.0 → 443.6 tok/s、+2.91%)。これは非公開の MTP ヘッドで測った数字なので、
  上の表とは t/s の絶対値が違います。[測定と但し書き](docs/bundle2-measurements.md)(英語)を参照してください。
- 古い数字: 過去の 9 月と 2026-10-02 の作業で、1 件ずつの生成は 1 秒に約 130〜210 トークンから約 260〜670 トークンになりました
  (文章の種類によって違う)。[2026-09](docs/ja/updates/2026-09.md) と [2026-10-02](docs/ja/updates/2026-10-02.md) を参照してください。

## 使う前に

1. **GPU とモデル。** RTX PRO 6000 Blackwell (96 GB)。ほかの sm120 カードは未検証です。
   重みは含みません。Normal は RadixArk/Qwen3.8-Flash-Next-NVFP4、hyper pro はそのモデルに
   ThinkingCap を重ねた手元のオーバーレイを使います。
2. **メインメモリ。** 既定設定のサーバープロセスで約 100 GiB(実測の最大 100.5 GiB)。
   プールを減らすには `FLASH_NEXT_HICACHE_GB` を下げます。メモリを減らす設定は
   [必要なものと起動方法](docs/ja/updates/2026-10-27.md#必要なものと起動方法)にあります。
3. **VRAM。** 最大 4 件同時、それぞれ 262,144 トークンの文脈で、画面表示用に VRAM を 7 GB 残します
   (`DISPLAY_RESERVE_GB=7`)。任意の専門家の置き場で VRAM を減らせます(「版と設定」参照)。
4. **初回起動では nvcc でカーネルをコンパイルします。** aiueo52 と貢献者が使ったマシンでは、
   入れたばかりの `3affa62` の最初の起動は 25.3 分でした(2026-12-01、12 CPU で `MAX_JOBS=2`。前の版の組み立ては約 47 分)。
   メモリの最大使用量は約 20 GiB でした。`PATH` に `nvcc`、ホスト側の C++ コンパイラー、`ninja` が必要です。
5. **出力。** Hyper pro は OEA(近似の MoE 経路)を有効にするので、出力が少し変わります。
   過去の実行では、greedy 設定でも毎回まったく同じ答えにはなりませんでした(「限界と注意」参照)。
6. **セキュリティ。** サーバーは 127.0.0.1 で待ち受けます。推論用の経路は既定では認証なしです。
   **認証するプロキシなしでネットワークに公開しないでください。**
   詳しくは[サーバーへのアクセスと秘密の伏せ字](docs/ja/updates/2026-10-27.md#サーバーへのアクセスと秘密の伏せ字)。

## 動かし方

フォークのブランチを取得したあと、上流の
[`BUILD.md`](https://github.com/jpezzulli/sglang-rtxpro6000/blob/16e5682aad6e3335f38ec8d5711176278f12a086/BUILD.md)
に従って venv を作り、有効にしてください(Python 3.12、PyTorch 2.13.0+cu130、FlashInfer 0.6.17、`nvcc` を含む CUDA 13 ツールキット)。
検証したのは、その venv と `serve-fast.sh` の組み合わせだけです。**このブランチを pip でインストールする方法(例: `pip install ./python`)は未検証・非対応です**。

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
# 上流の BUILD.md に従って venv を作り、有効にしてから続けてください。
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py
export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4   # hyper pro: model-overlay-orig ディレクトリ
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa  # hyper pro は FLASH_NEXT_EDITION=hyperpro
```

サーバーは `PORT`(既定 `8001`)で、モデル名 `flash-next` の OpenAI 互換 API を `/v1` 以下で提供します。
全部の手順と設定: [必要なものと起動方法](docs/ja/updates/2026-10-27.md#必要なものと起動方法)と
[フォークの README](https://github.com/aiueo52/sglang-rtxpro6000/blob/7fc255d6592021900e0b0f6aec18b5ee54cc70f8/README.md)。

任意: 公開の H4 ヘッドを使うには、H4 を入れたモデルのフォルダを作り、`TARGET_MODEL` をそこに向けます。ほかは変わりません。
手順: [フォークで使う](docs/ja/updates/2026-11-30.md#フォークで使う)。

## 版と設定

| 名前 | 何をするか | 詳しく |
|---|---|---|
| `normal` 版(既定) | Qwen3.8-Flash-Next NVFP4 | [2026-10-27](docs/ja/updates/2026-10-27.md) |
| `hyperpro` 版 | ThinkingCap (Qwen3.8-Flash-Next NVFP4)。OEA 有効 | [動作中の OEA 制御](docs/ja/updates/2026-10-27.md#動作中の-oea-制御hyperpro) |
| `CONC=4`(既定)/ `CONC=8` / `CONC=1` | `CONC=8` では `adaptive/w16_c8.json` を使います。`CONC=1` は同時に受け付ける数を 1 件に制限する設定ではありません。`CONC=6` は未検証です | [同時処理](docs/ja/updates/2026-10-27.md#同時処理と先読み幅の設定) |
| `EXPERT_TIER_K=<K>`(任意) | MoE の層ごとに K 人の専門家を VRAM に置きます。既定は切。FlashInfer-VT に 2026-11-08 の H40 の patch が入っていると起動しません(先に H40 なしで作り直す) | [専門家の置き場](docs/ja/updates/2026-10-27.md#任意-専門家の置き場vram-を減らす) |
| `HB_BUNDLE2=1`(フォークの既定) | 測った `wa` の構成のときに H35a と H38 の旗を設定します | [2026-11-08](docs/ja/updates/2026-11-08.md) |
| `SGLANG_QSA_RELATIVE_PREFILL=1`(任意・実験中) | 100,000 トークンを大きく超える入力向けの QSA prefill の計算。既定は切。出力は完全には一致しません | [2026-11-12](docs/ja/updates/2026-11-12.md) |
| 公開の MTP ヘッド H4(任意) | チェックポイントの先読み役を差し替えます。変わるのは速さで、答えは変わりません | [2026-11-30](docs/ja/updates/2026-11-30.md#フォークで使う) |
| H4 の先読みの繰り返しの削り(2026-11-30 からフォークの既定) | 削り 1〜4 は組み込み済みで入(`HBMTP_PB_TRIMn=0` で 1 つずつ切)。削り 5 は切のまま。出力は同じ。patch で測った 1 回の計算の時間 −0.46〜−0.63 %、全体の速さの差はぶれの範囲 | [フォークの `h4-trims/README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/b4dab6f5cf14237f975c047dad8df70eddc98ee4/h4-trims/README.md)(英語) |
| `wa` 設定 | 先読み幅を自動で切り替え | [どうやって速くしたか](docs/ja/how-it-works.md) |
| `w4` / `w16` 設定 | 先読み幅 4 / 先読み幅 16(過去の 9 月の表) | [2026-09](docs/ja/updates/2026-09.md) |

## どうやって速くしたか(短い説明)

1 件ずつ処理するとき、1 回の計算で GPU は、モデルの重みをメモリから読みながら、小さな計算を長く順番に行います。
速くする方法は 2 つです: **1 回の計算で確定できる文字数を増やす(先読み)**ことと、**1 回の計算にかかる時間を減らす**ことです。
日付のない項目は、過去の 9 月と 2026-10-02 の構成のものです。

- **広く、軽い先読み:** 候補の単語を絞った表(トークンマップ)、広い先読み幅、幅を自動で切り替える仕組み(`wa`)、
  追加学習した MTP ヘッド。
- **重みを 8 ビット(FP8)で読む**、Triton で自作した W8A16 GEMV。
- **小さな計算をまとめて減らす:** KV-FP8 の書き込みの融合、ハイパーコネクションの混合、正規化の融合など。
- **専門家(MoE)部分の段取りを FlashInfer の中でまとめた:** CUTLASS の fused-MoE 経路への 6 個の変更。
- **1 か所からしか使われない専門家の計算の省略:** モデルの計算結果を変えます。`PRUNE_TAU=0` で無効にできます。
- **2026-10-02:** 固定の手間の削減、温度ありの出力の正しさの修正、リジェクションサンプリング、指定したときだけの 524,288 トークンの文脈。
- **2026-10-27:** 最大 4 件同時、メインメモリの階層型プレフィックスキャッシュ、先読み幅を自動調整する MTP 投機的デコード。
- **2026-11-30:** 公開の MTP ヘッド(H4)。重みのファイルを直接・まとめて読む、
  メインメモリのピン留めを別のスレッドで行う、NVFP4 のスケールの並べ替えを GPU で行う、などで起動を速くしました(2026-11-30 から公開のフォークにあります)。

全文: [`docs/ja/how-it-works.md`](docs/ja/how-it-works.md)。項目ごとの根拠: [`docs/optimizations.md`](docs/optimizations.md)(英語)。
理屈の上限: [`docs/roofline.md`](docs/roofline.md)(英語)。

## うまくいかなかったこと

失敗した実験も、採用したものと同じくらい役に立ちます。例: 標準の 8 ビット計算(CUTLASS W8A8 GEMM)、n-gram の先読み、
重みを 4 ビット(NVFP4)にした GEMV、1 つの巨大な計算にまとめる方式(megakernel)、GPU の L2 キャッシュへの先読み。
一覧: [`docs/ja/what-did-not-work.md`](docs/ja/what-did-not-work.md)。数字の全部: [`docs/rejected.md`](docs/rejected.md)(英語)。
最新: 学習なしで 8 つの層を飛ばす方法は、生成は速くなりましたが精度が落ちました(GSM8K 200 問で 108 → 81)。
2026-11-30 に取りやめました([詳しく](docs/ja/updates/2026-11-30.md#取りやめ-学習なしで層を飛ばす))。

## 自分で再現するには

公開のフォーク(2026-10-27 のリリースとそのあとの変更)は、上の「動かし方」に従ってください。以下は過去の 2026-10-02 の構成を作り直す手順です。
[`docs/reproduce.md`](docs/reproduce.md) に詳しい手順があります(英語)。概要: 土台フォークを取得 → `patches/sglang/apply.sh` →
環境を作る → `patches/flashinfer/apply.sh` → モデルをダウンロード → 公開の候補単語の表 `tokenmaps/public/public_49152.pt` を使うか、自分で作る(`tokenmaps/`)→
`launch/serve-fast.sh wa` で起動 → `bench/` の `fnbench` で計測。

## 限界と注意

全部の一覧(過去の 9 月と 2026-10-02 の構成): [`docs/ja/limitations.md`](docs/ja/limitations.md)。

- **公開していないもの。** 非公開のデータで追加学習した先読み役(MTP ヘッド)と非公開の候補単語の表は公開していません。
  計測では、公開の部品のほうが遅い結果でした(数字は各更新のページ)。
  公開のデータで学習した [H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) は、非公開のヘッドの約 −4 %〜+3 % です
  ([2026-11-30](docs/ja/updates/2026-11-30.md#公開の-mtp-ヘッドh4))。
- **手元の版とフォークの違い。** 2026-11-30 の起動・速さ・精度の数字は、フォークの上に積んだ手元の木で測りました。
  その起動と生成の変更は 2026-11-30 に公開のフォークに入りました。ただし、この機械で作った FlashInfer に結びついた設定(tactic rows)は
  入れていません。2026-12-01 に測ったフォークそのものは、c=1 と 4 同時で手元の版の約 2 % 以内です。
  32k の読み込みは、tactic rows が効く normal 版で 4 % 低くなります。
- **問題文の種類が少ない。** 「考える」モード ON なので、数えたトークンの大半は考えている途中の文字です。
- **計測のぶれ。** 同じ GPU で 4K・160 Hz の画面も表示しています。比較は同じ時間帯に行いました。
- **毎回まったく同じ答えにはならない。** 一部の計算が足し算の順番に依存するため、greedy 設定でも出力や当たりが少し変わります。
- **省略(枝刈り)はモデルの計算を変えます。** 「差が見つからない」は「劣らないことの証明」ではありません。

## 読むページ

| したい事 | 読むページ |
|---|---|
| 公開のフォークを動かす | [動かし方](#動かし方)、[必要なものと起動方法](docs/ja/updates/2026-10-27.md#必要なものと起動方法)、[フォークの README](https://github.com/aiueo52/sglang-rtxpro6000/blob/7fc255d6592021900e0b0f6aec18b5ee54cc70f8/README.md) |
| 最新の結果を見る | [2026-11-30](docs/ja/updates/2026-11-30.md)。ジャンル別の表: [公開のフォーク、2026-12-01](#ジャンル別の表公開のフォーク2026-12-01) |
| 過去の 2026-10-02 の構成を作り直す | [`docs/reproduce.md`](docs/reproduce.md)(英語) |
| それぞれの工夫が何をするか知る | [`docs/optimizations.md`](docs/optimizations.md)(英語)、[`docs/ja/how-it-works.md`](docs/ja/how-it-works.md) |
| 失敗したものを見る | [`docs/rejected.md`](docs/rejected.md)(英語)、[`docs/ja/what-did-not-work.md`](docs/ja/what-did-not-work.md) |
| 速さの上限を知る | [`docs/roofline.md`](docs/roofline.md)(英語) |
| 数字の測り方を確かめる | [`docs/measurement.md`](docs/measurement.md)(英語)、[`docs/ja/limitations.md`](docs/ja/limitations.md) |
| 自分の候補単語の表を作る | [`tokenmaps/README.md`](tokenmaps/README.md)(英語) |
| 公開の MTP ヘッドを使う | [Hugging Face の H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4)、[フォークでの使い方](docs/ja/updates/2026-11-30.md#フォークで使う) |
| 自分の MTP ヘッドを学習する | [`docs/train-your-own-mtp-head.md`](docs/train-your-own-mtp-head.md)、[`docs/public-data-mtp-head.md`](docs/public-data-mtp-head.md)(英語) |
| 日付つきの経緯を読む | [`docs/timeline.md`](docs/timeline.md)、[`docs/lab-notes/`](docs/lab-notes/)(英語) |
| このリポジトリのファイルを探す | [`docs/ja/repository-layout.md`](docs/ja/repository-layout.md) |
| 全部の説明ページを見る | [`docs/README.md`](docs/README.md)(英語) |

## 更新の歴史

| 日付 | 変わったこと | 全文 |
|---|---|---|
| 2026-11-30(最新) | 公開の MTP ヘッド H4 を Hugging Face に。手元の本番の版の起動が約 170 秒 → 34〜37 秒(起動と生成の変更は 2026-11-30 から公開のフォークに)。速さと精度の測り直し。層を飛ばす試みの取りやめ | [2026-11-30](docs/ja/updates/2026-11-30.md) |
| 2026-11-27 | フォークに H4 の先読みの繰り返しを軽くする任意の patch を追加(`h4-trims/`、既定は切) | [フォークの `h4-trims/README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/27c312ce9ce8d051e07689e96afe9f4a23d7c324/h4-trims/README.md)(英語) |
| 2026-11-12 | フォークに実験中の QSA prefill の設定を追加(既定は切) | [2026-11-12](docs/ja/updates/2026-11-12.md) |
| <a id="2026-年-11-月-8-日の束-2-公開準備"></a>2026-11-08 | 束 2 の公開準備: H35a と H38 の起動スクリプトの既定値、FlashInfer への H40 の patch | [2026-11-08](docs/ja/updates/2026-11-08.md) |
| <a id="2026-年-10-月-27-日の更新"></a>2026-10-27 | フォークのリリース(最後の全体のリリース): 最大 4 件同時、normal と hyperpro の 2 つの版、任意の専門家の置き場 | [2026-10-27](docs/ja/updates/2026-10-27.md) |
| <a id="2026-年-10-月の更新"></a>2026-10-02 | 固定の手間の削減、温度ありの出力の正しさの修正、リジェクションサンプリング、524,288 トークンの文脈 | [2026-10-02](docs/ja/updates/2026-10-02.md) |
| 2026-09 | 9 月の調査: `w4` / `w16` / `wa` の起動設定、見出しの表と最終版の表 | [2026-09](docs/ja/updates/2026-09.md) |

## 中身の一覧

トップレベルの各ディレクトリの中身(パッチ、起動スクリプト、計測結果、計測用ツール、GPU 計算部品、候補単語の表、MTP の学習):
[`docs/ja/repository-layout.md`](docs/ja/repository-layout.md)。

## モデルカードとライセンス

モデルの重みにはコードとは別の条件があります。使用前にモデルカードと、リンク先のライセンスを読んでください:

- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) (revision `de4b8e4`): 元のモデル。LICENSE ファイルは Qwen Community License 1.0 で、一部の商用利用に条件があります。
- [bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4/tree/df3922b21fc28a8604cc9b31451495690d155194) (revision `df3922b`): LICENSE ファイルは Qwen Community License 1.0 で、一部の商用利用に条件があります。
- [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) (revision `7b71922`): カードのライセンス欄は `other` で、条件は元のモデルを参照するように記載されています。
- [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4/tree/cbae682eb40e1deac2991fd5691ad2a8835d7d15) (revision `cbae682`): 私たちの公開の MTP ヘッド。Qwen3.8-Flash-Next から作ったものなので、Apache-2.0 ではなく Qwen Community License 1.0 です。

フォークでは、公開マップ 2 つと、それぞれの `.sources.json` の計 4 ファイルは、**Apache-2.0 ではなく CC BY-SA 4.0** です。帰属表示と出典の利用上の注意は、フォークの `THIRD_PARTY_NOTICES.md` を参照してください。

- ライセンス上の理由で、MUSA の `fused_add_rms_norm_kernel.mu` と Hunyuan3D の `rasterizer.cpp`、`rasterizer_gpu.cu`、`rasterizer.h`、`mesh_processor.cpp` を削除しました。そのため、この版では MUSA の fused-add-RMSNorm カーネルと Hunyuan3D のラスタライザー・メッシュ拡張は使えません。

## ライセンス

Apache License 2.0(`LICENSE`)。土台の SGLang・FlashInfer と同じです。変更元のプロジェクトは `NOTICE` に記載。
一部のパッチは flash-linear-attention(MIT)と causal-conv1d(BSD-3-Clause)由来のファイルに触れており、
その部分は元のライセンスのままです(本文は `licenses/`、対象は `NOTICE`)。
公開の候補単語の表 2 つ(`tokenmaps/public/public_49152.pt`、`tokenmaps/public/public_32768.pt`)とそれぞれの出典ファイルは、Wikipedia などの公開データから作ったため、
CC BY-SA 4.0 で提供します(帰属表示は `NOTICE`)。
モデルの重みは含みません。Qwen3.8-Flash-Next は Apache-2.0 ではなく Qwen Community License 1.0
(https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/LICENSE)の下にあります。このリポジトリにモデルのファイルは含まれていません。実装と計測の多くは、作者の指示のもと AI コーディングアシスタントと一緒に行いました。
数字はすべて作者のパソコンで計測したものです。
