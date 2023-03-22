# 富士通 Supercomputer PRIMEHPC FX1000/FX700 上の TensorFlow 構築手順

## 目次

1. [はじめに](#1-はじめに)
1. [環境と前提条件](#2-環境と前提条件)
1. [インストール手順](#3-インストール手順)
1. [トラブルシューティング](#4-トラブルシューティング)
1. [ソフトウェア版数一覧](#5-ソフトウェア版数一覧)

## 1. はじめに

本書は富士通Supercomputer PRIMEHPC FX1000, FX700 上に TensorFlow をインストールするための手順書です。  
また、サンプルとしていくつかの重要モデルを FX1000, FX700 用に最適化したものをインストール、実行するための手順も提供します。

TensorFlow のビルドは、インターネットに直接 (またはproxy経由で) アクセスできるシステム上で行う必要があります。
なお、企業の実験室など外部と遮断された環境に対する「オフラインインストール」は対応していません。

### 1.1. 用語について
本書では以下の用語・略語を使用します。

|用語・略語 | 意味 |
|-|-|
|オンラインインストール|インターネットに直接アクセスできるシステムにTensorFlowをインストールすること|
|インストール対象システム|TensorFlowをインストールする対象システム|
|TCS|FX1000のジョブ実行スケジューラやコンパイラ・ライブラリ環境 (Technical Computing Suite)|
|CP|FX700のコンパイラ・ライブラリ環境 (Compiler Package)|

## 2. 環境と前提条件

### 2.1. インストール対象システム
- PRIMEHPC FX1000 または FX700
- FX700 の場合
  - RHEL 8.x または CentOS 8.x がインストールされていること
  - FCC で環境を構築するなら Compiler Package V10L20がインストールされていること
- 以下のパッケージ、コマンドがインストール済であること  
  make gcc cmake libffi-devel gcc-gfortran numactl git patch unzip
  tk tcsh tcl lsof python3 pciutils  
  (Mask-RCNN サンプルモデルを実行する場合)  libxml2 libxslt libxslt-devel libxml2-devel
- 空き容量100GB以上のストレージがあること  

なお、NFS上でのビルド、実行はNFSサーバの性能や設定により予期せぬトラブルが起こることがありますのでご注意ください。  
ローカルに接続されたストレージか、十分に高速なネットワークストレージを使うことをお薦めします。

### 2.2. インストール後のディレクトリ構成
インストール後のディレクトリ構成は以下のようになります。
それぞれディレクトリ PREFIX, VENV_PATH, TCSDS_PATH はインストール用の設定ファイル `env.src` で指定します。
TENSORFLOW_TOP も含めた4ディレクトリは、互いに独立したディレクトリを指定するようにしてください。
(あるディレクトリが、別のディレクトリの下にならないようにしてください)
 
<pre>
  PREFIX  (ローカルバイナリ置き場)
    +- bin (Python など)
    +- lib

  VENV_PATH  (TensorFlow実行に必要なpythonモジュール置き場)
    +- bin (activate)
    +- lib (pip でインストールするパッケージ類)

  TCSDS_PATH  (富士通コンパイラ、※: 手順実行前にインストール済)
    +- bin (fcc, FCC など)
    +- lib64

  TENSORFLOW_TOP  (TensorFlow ソース一式、または<A href>https://www.github.com/fujitsu/tensorflow</A>からダウンロードしたもの)
    +- tensorflow
    +- third_party
    +- fcc_build_script (TensorFlow構築スクリプト)
         +- down  (ダウンロードしたファイル格納)
         +- sample_script (ResNet, OpenNMT, BERT, Mask RCNN 各モデルのソースと学習データ、構築スクリプト)
</pre>

### 2.4. proxy 設定について
お使いの環境が、外部アクセスにproxyを通す必要がある環境の場合、以下の環境変数を設定してください。  
(user, pass, proxy_url, port はお使いの環境に合ったものに置き換えてください。)  
  
```sh
$ export http_proxy=http://user:pass@proxy_url:port
$ export https_proxy=https://user:pass@proxy_url:port
```  
  
注: curl, wget, git, pip3, bazel, は上記環境変数を認識するので、rc や .gitconfig の設定は不要です。

## 3. インストール手順

大まかな流れは以下のようになります。

1. [前準備 (オンラインインストール)](#31-前準備-詳細)
   - [3.1-A. ソース一式をダウンロードする](#31-A-ソース一式をダウンロードする)  
   - [3.1-B. env.srcを編集する](#31-B-envsrcを編集する)   
1. [インストール対象システム手順  (オンラインインストール)](#32-インストール対象システム手順-詳細)
   - [3.2-A. TensorFlow本体をビルドする](#32-A-TensorFlow本体をビルドする)
   - [3.2-B. (オプショナル) サンプルモデルを追加する](#32-B-オプショナル-サンプルモデルを構築する)

### 3.1. 前準備 (詳細)

#### 3.1-A. ソース一式をダウンロードする

```sh
$ git clone https://github.com/fujitsu/tensorflow.git
$ cd tensorflow                       # これ以降このディレクトリを TENSORFLOW_TOP と呼びます
$ git checkout -b r2.11_for_a64fx origin/r2.11_for_a64fx
$ cd fcc_build_script
```

以降の例では /home/user/tensorflow を TENSORFLOW_TOP として例示してあります。

#### 3.1-B. env.srcを編集する

env.src は構築方法やディレクトリを指示するための設定ファイルです。
`$TENSORFLOW_TOP/fcc_build_script` にあります。

設定は大きく2つの部分に分れています。

- 構築の方法を制御する
  | フラグ名 | 初期設定値 | 意味 | 補足 |
  |-|-|-|-|
  |`fjenv_use_venv` | true | true だと VENVを使う | 設定なしは動作未検証です |
  |`fjenv_use_fcc` | true | true だと FCCを使う | 設定なしは動作未検証です |

  なお、これらのフラグは'env.src'でシェル変数として定義されていますが、
  'env.src' 外で環境変数として設定することもできます。
  その場合、環境変数の設定が 'env.src' の設定よりも優先されます。

- 構築ディレクトリを設定する  
  ディレクトリ構成図は[2.3](#2-3-インストール後のディレクトリ構成)を参照してください。

  | 変数名 | 意味 | 補足 |
  |-|-|-|
  |`PREFIX` | この構築手順で生成される実行ファイルをインストールするディレクトリ | |
  |`VENV_PATH` | VENVをインストールするディレクトリ名 | `use_venv=true` のとき有効 |
  |`TCSDS_PATH` | TCS, CP のベースディレクトリ名 (ベースディレクトリ: bin, lib などを含むディレクトリ) | `use_fcc=true` のとき有効 |

これ以外の設定もありますが、変更の必要はありません。

### 3.2. インストール対象システム手順 (詳細)

#### 3.2-A. TensorFlow本体をビルドする

数字で始まるスクリプトを順次実行していきます。
以下の例は対話型シェルでインストールする場合の例です。コメントの後ろにおおよその所要時間を示してあります (FX700 2.0GHz 48core の実測結果)。  

ジョブ制御システムを使用する場合は、たとえば一連のビルドスクリプトを実行するバッチスクリプトを作成して投入してください。
その際のバッチスクリプトは、構築スクリプトがエラーした時点で終了するようにしておくことをお勧めします (bashスクリプトなら一連のスクリプト走行の前に`set -e` を実行する)。

`[option]` はスクリプトに渡すオプションです。省略した場合はビルドを実行します。

スクリプトは、すでにビルド済みの場合は再ビルドしないようになっているので、
再ビルドしたい場合は `rebuild` を指定してください。  

**`clean` と間違えないようにしてください。`clean` を指定するとダウンロード済みのファイルを消去します。**

```sh
$ pwd
/home/user/tensorflow/fcc_build_script          # $TENSORFLOW_TOP/fcc_build_script

$ bash 01_python_build.sh          [option]     # python のビルドとインストール (6分)
$ bash 02_bazel_build.sh           [option]     # bazel のインストール (18分)
$ bash 03_make_venv.sh             [option]     # VENV 作成 (< 1分)
$ bash 04_numpy_scipy.sh           [option]     # NumPy, SciPy のビルド (90分)
$ bash 05-1_build_batchedblas.sh   [option]     # BatchedBlas のビルド (< 1分)
$ bash 05_tf_build.sh              [option]     # TensorFlow のビルド (120分)
$ bash 07_horovod_install.sh       [option]     # Horovod のインストール (4分)
```

正しくビルドできたかどうかの確認にはサンプルモデル01_ResNet (下記) を実行してください。

#### 3.2-B. (オプショナル) サンプルモデルを構築する

sample_script 配下に各サンプルモデルごとのディレクトリがあります。
そのディレクトリ内にある、数字で始まるシェルスクリプトを、
数字の小さい方から順番に実行してください。

以下に構築方法と実行性能確認方法を示します。
なお、実行性能については、深層学習モデルの実行速度は10~20%のくらいの変動があるため、
本書に記載した実行速度を目安に、おおよそその範囲にあれば正しく構築できていると判断できます。

**注意: ここで提供したサンプルモデルは、動作確認や性能分析用途に、オリジナルを若干変更してあります。
プロファイル採取のために乱数シードを固定してあったり、一定回数の実行で中断するように設定していることもあるので、
実際の学習にはそのまま使わないようにしてください。**

**また、サンプルモデルの走行スクリプトの設定は、必ずしも最速になっているわけではないことに留意してください。**

#### 01_resnet

google の公式モデル(TensorFlow v1.x用)を使用します。
https://github.com/tensorflow/models/tree/v2.0/official/r1/resnet  
Tag: v2.0 (2019/10/15)

```sh
$ pwd
/home/user/tensorflow/fcc_build_script/sample_script/01_resnet

$ bash 10_setup_resnet.sh  [option]  # モデル構築 (< 1分)
$ bash run1proc.sh                   # 動作確認 (1ノード, 1プロセス、12コア, ダミーデータ)
$ bash run1node.sh                   # 動作確認 (1ノード, 4プロセス、12コア/プロセス, ダミーデータ)
```

2ノード以上を使用するスクリプトは提供していないので、`run1node.sh` の内容を参考に作成してください。

実行結果確認方法は以下の通りです。(矢印の部分)

```
    $ bash run1proc.sh
	(中略)
    INFO:tensorflow:cross_entropy = 7.4511466, learning_rate = 0.0, train_accuracy = 0.0
    INFO:tensorflow:cross_entropy = 7.4511466, learning_rate = 0.0, train_accuracy = 0.0
    I0318 15:54:36.500785 281473173796960 basic_session_run_hooks.py:265] cross_entropy = 7.4511466, learning_rate = 0.0, train_accuracy = 0.0
    INFO:tensorflow:loss = 8.846681, step = 0
    I0318 15:54:36.504131 281473173796960 basic_session_run_hooks.py:265] loss = 8.846681, step = 0
    INFO:tensorflow:global_step/sec: 0.118669
    I0318 15:54:44.926536 281473173796960 basic_session_run_hooks.py:716] global_step/sec: 0.118669
    INFO:tensorflow:loss = 8.846681, step = 1 (8.423 sec)
    I0318 15:54:44.927290 281473173796960 basic_session_run_hooks.py:263] loss = 8.846681, step = 1 (8.423 sec)
    INFO:tensorflow:global_step/sec: 0.224107
    I0318 15:54:49.388653 281473173796960 basic_session_run_hooks.py:716] global_step/sec: 0.224107
--> INFO:tensorflow:loss = 8.840351, step = 2 (4.462 sec)
    I0318 15:54:49.389361 281473173796960 basic_session_run_hooks.py:263] loss = 8.840351, step = 2 (4.462 sec)
    INFO:tensorflow:global_step/sec: 0.222788
    I0318 15:54:53.877215 281473173796960 basic_session_run_hooks.py:716] global_step/sec: 0.222788
--> INFO:tensorflow:loss = 8.822441, step = 3 (4.489 sec)
	(中略)
    I0318 15:56:19.349525 281473173796960 evaluation.py:250] Starting evaluation at 2023-03-18T15:56:19
    INFO:tensorflow:Graph was finalized.
    I0318 15:56:21.051177 281473173796960 monitored_session.py:240] Graph was finalized.
    INFO:tensorflow:Restoring parameters from /home/user/tensorflow/fcc_build_script/sample_script/01_resnet/run_20230318_155330/model.ckpt-20
    I0318 15:56:21.052141 281473173796960 saver.py:1410] Restoring parameters from /home/user/tensorflow/fcc_build_script/sample_script/01_resnet/run_20230318_155330/model.ckpt-20
    INFO:tensorflow:Running local_init_op.
    I0318 15:56:22.757152 281473173796960 session_manager.py:526] Running local_init_op.
    INFO:tensorflow:Done running local_init_op.
    I0318 15:56:22.860401 281473173796960 session_manager.py:529] Done running local_init_op.
    INFO:tensorflow:step = 1 time = 46.994 [sec]
    I0318 15:57:10.711219 281473173796960 resnet_run_loop.py:760] step = 1 time = 46.994 [sec]
--> INFO:tensorflow:step = 2 time = 45.479 [sec]
    I0318 15:57:56.190541 281473173796960 resnet_run_loop.py:760] step = 2 time = 45.479 [sec]
    INFO:tensorflow:Evaluation [2/20]
    I0318 15:57:56.191018 281473173796960 evaluation.py:163] Evaluation [2/20]
--> INFO:tensorflow:step = 3 time = 45.894 [sec]
	(中略)
```

各ステップの実行時間が表示されます。最初に学習を20ステップ、その後推論を20ステップ行います。
1ステップ目は初期化も行うため時間がかかるので、2ステップ目以降にかかる時間を確認してください。

FX700(2.0GHz) の場合、
`run1proc.sh` も `run1node.sh` も学習で約5秒、推論で約46秒ならば正しく実行できています。

なお、`run1node.sh` はTensorFlowを4つ起動し、各TensorFlowが`run1proc.sh`と同じ条件の学習・推論を行うので、
全体の処理量は4倍になっています。このため、ひとつのTensorFlowの結果で比べると `run1proc.sh`よりも多少1ステップの実行時間が長くなります。

#### 02_OpenNMT

英語とドイツ語の文を対で入力し、翻訳の学習します。

https://github.com/OpenNMT/OpenNMT-tf/tree/v2.30.0  
Tag: v2.30.0 (2022/12/12)

```sh
$ pwd
/home/user/tensorflow/fcc_build_script/sample_script/02_OpenNMT

$ bash 20_setup_OpenNMT.sh  [options]    # セットアップ (20分)
$ bash run1proc.sh                       # 動作確認 (1ノード, 1プロセス、24コア, 英文-独文)
$ bash run1node.sh                       # 動作確認 (1ノード, 2プロセス、24コア/プロセス, 英文-独文)
```

2ノード以上を使用するスクリプトは提供していないので、`run1node.sh` の内容を参考に作成してください。

実行結果確認方法は以下の通りです。(矢印の部分)

```
    2023-03-18 16:52:44.091000: I runner.py:290] Number of model weights: 260 (trainable = 260, non trainable = 0)
    2023-03-18 16:52:44.784000: I runner.py:290] Step = 1 ; steps/s = 0.00, source words/s = 0, target words/s = 0 ; Learning rate = 0.000000 ; Loss = 10.416251
    2023-03-18 16:52:48.874000: I training.py:174] Saved checkpoint run_20230318_164914/testrun/ckpt-1
    2023-03-18 16:53:06.891000: I runner.py:290] Step = 2 ; steps/s = 0.00, source words/s = 0, target words/s = 0 ; Learning rate = 0.000000 ; Loss = 10.417956
    2023-03-18 16:53:24.360000: I runner.py:290] Step = 3 ; steps/s = 0.06, source words/s = 245, target words/s = 278 ; Learning rate = 0.000000 ;Loss = 10.416798
    2023-03-18 16:53:41.867000: I runner.py:290] Step = 4 ; steps/s = 0.06, source words/s = 251, target words/s = 280 ; Learning rate = 0.000001 ;Loss = 10.415548
        (中略)
--> 2023-03-18 16:55:27.718000: I runner.py:290] Step = 10 ; steps/s = 0.06, source words/s = 250, target words/s = 271 ; Learning rate = 0.000001 ; Loss = 10.405303
--> 2023-03-18 16:55:45.243000: I runner.py:290] Step = 11 ; steps/s = 0.06, source words/s = 243, target words/s = 282 ; Learning rate = 0.000001 ; Loss = 10.401007
--> 2023-03-18 16:56:02.811000: I runner.py:290] Step = 12 ; steps/s = 0.06, source words/s = 243, target words/s = 276 ; Learning rate = 0.000002 ; Loss = 10.394763
--> 2023-03-18 16:56:20.551000: I runner.py:290] Step = 13 ; steps/s = 0.06, source words/s = 234, target words/s = 276 ; Learning rate = 0.000002 ; Loss = 10.393161
--> 2023-03-18 16:56:38.343000: I runner.py:290] Step = 14 ; steps/s = 0.06, source words/s = 254, target words/s = 272 ; Learning rate = 0.000002 ; Loss = 10.389236
--> 2023-03-18 16:56:55.737000: I runner.py:290] Step = 15 ; steps/s = 0.06, source words/s = 247, target words/s = 284 ; Learning rate = 0.000002 ; Loss = 10.380897
--> 2023-03-18 16:57:13.350000: I runner.py:290] Step = 16 ; steps/s = 0.06, source words/s = 247, target words/s = 278 ; Learning rate = 0.000002 ; Loss = 10.376546
--> 2023-03-18 16:57:31.188000: I runner.py:290] Step = 17 ; steps/s = 0.06, source words/s = 247, target words/s = 268 ; Learning rate = 0.000002 ; Loss = 10.375769
```

各ステップで出力される target words/s を確認します。
開始直後は性能が不安定なので10ステップ目以降を見てください。

FX700(2.0GHz)の場合、`run1proc.sh` なら約280 target words/sec,
`run1node.sh` なら約480 target words/sec 程度なら正しく動作しています。

#### 03_Bert

google の公式モデルを使用します。

https://github.com/tensorflow/models/tree/v2.11.3/official/legacy/bert  
Tag: v2.11.3 (2022/01/19)

※: 以前は事前学習とファインチューニング2つのタスクを用意していましたが、
演算処理内容は両者はほぼ同じなので、より重たい事前学習の方だけにしました。

```sh
$ pwd
/home/user/tensorflow/fcc_build_script/sample_script/03_Bert

$ bash 300_setup_bert.sh                [options]      # セットアップ (5分)
$ bash 311_create_pretraining_data.sh   [options]      # 事前学習タスクのデータ作成 (1分)
$ bash run1proc.sh                                     # 事前学習タスク実行 (1ノード, 1プロセス、24コア)
$ bash run1node.sh                                     # 事前学習タスク実行 (1ノード, 2プロセス、24コア/プロセス)
```

2ノード以上を使用するスクリプトは提供していないので、`run1node.sh` の内容を参考に作成してください。

実行結果確認方法は以下の通りです。(矢印の部分)

```
    I0318 17:13:16.761196 281473232451680 model_training_utils.py:288] Loading from checkpoint file completed
    I0318 17:14:08.086691 281473232451680 model_training_utils.py:518] Train Step: 1/20  / loss = 11.608283996582031  masked_lm_accuracy = 0.000000 lm_example_loss = 10.982115  next_sentence_accuracy = 0.687500  next_sentence_loss = 0.626170
    I0318 17:14:08.088257 281473232451680 keras_utils.py:145] TimeHistory: 51.18 seconds, 0.94 examples/second between steps 0 and 1
    I0318 17:14:13.006247 281473232451680 model_training_utils.py:518] Train Step: 2/20  / loss = 11.594138145446777  masked_lm_accuracy = 0.000000 lm_example_loss = 10.979274  next_sentence_accuracy = 0.687500  next_sentence_loss = 0.614864
    I0318 17:14:13.006942 281473232451680 keras_utils.py:145] TimeHistory: 4.88 seconds, 9.84 examples/second between steps 1 and 2
    I0318 17:14:17.868535 281473232451680 model_training_utils.py:518] Train Step: 3/20  / loss = 11.417460441589355  masked_lm_accuracy = 0.000000 lm_example_loss = 10.816668  next_sentence_accuracy = 0.729167  next_sentence_loss = 0.600792
        (中略)
--> I0318 17:14:47.386056 281473232451680 keras_utils.py:145] TimeHistory: 4.86 seconds, 9.87 examples/second between steps 8 and 9
    I0318 17:14:52.279267 281473232451680 model_training_utils.py:518] Train Step: 10/20  / loss = 8.686444282531738  masked_lm_accuracy = 0.029586  lm_example_loss = 8.016586  next_sentence_accuracy = 0.458333  next_sentence_loss = 0.669858
--> I0318 17:14:52.279922 281473232451680 keras_utils.py:145] TimeHistory: 4.86 seconds, 9.87 examples/second between steps 9 and 10
    I0318 17:14:57.253912 281473232451680 model_training_utils.py:518] Train Step: 11/20  / loss = 8.3251953125  masked_lm_accuracy = 0.052891  lm_example_loss = 7.692281  next_sentence_accuracy = 0.666667  next_sentence_loss = 0.632915
--> I0318 17:14:57.254559 281473232451680 keras_utils.py:145] TimeHistory: 4.94 seconds, 9.71 examples/second between steps 10 and 11
    I0318 17:15:02.157380 281473232451680 model_training_utils.py:518] Train Step: 12/20  / loss = 8.080007553100586  masked_lm_accuracy = 0.056860  lm_example_loss = 7.410184  next_sentence_accuracy = 0.583333  next_sentence_loss = 0.669823
        (中略)
```

各ステップで出力される examples/second を確認します。
開始直後は性能が不安定なので10ステップ目以降を見てください。
FX700(2.0GHz)の場合、
`run1proc.sh`, `run1node.sh` とも 9.5~10 examples/sec なら正しく動作しています。

なお、`run1node.sh` では2プロセスがそれぞれの結果を出力します。全体の処理量はこれらの合計になります。
このため、ひとつのプロセスの出力結果で比べると `run1proc.sh`よりも多少性能が下がることに注意してください。

```
        (中略)
    I0320 09:52:47.262619 281473322301712 keras_utils.py:145] TimeHistory: 4.98 seconds, 9.65 examples/second between steps 11 and 12
    I0320 09:52:47.262978 281473479260432 keras_utils.py:145] TimeHistory: 4.98 seconds, 9.65 examples/second between steps 11 and 12
    I0320 09:52:52.275244 281473322301712 keras_utils.py:145] TimeHistory: 5.00 seconds, 9.60 examples/second between steps 12 and 13
    I0320 09:52:52.276695 281473479260432 keras_utils.py:145] TimeHistory: 5.01 seconds, 9.58 examples/second between steps 12 and 13
        (中略)
```

#### 04_Mask-R-CNN

google の公式モデルを使用します。

https://github.com/tensorflow/models/tree/master/research/object_detection  
Commit id: dc4d11216b (2020/11/8)

```sh
$ pwd
/home/user/tensorflow/fcc_build_script/sample_script/04_Mask-R-CNN

$ bash 40_setup_mask-r-cnn.sh   [options]    # セットアップ (25分)
$ bash 41_dataset.sh                         # 学習データ(26GB)ダウンロードと加工 (3時間30分)
$ bash run1proc.sh                           # タスク実行 (1ノード, 1プロセス、24コア)
$ bash run1node.sh                           # タスク実行 (1ノード, 2プロセス、24コア/プロセス)
```

実行結果確認方法は以下の通りです。(矢印の部分)

```
    INFO:tensorflow:Step 1 per-step time 190.637s loss=8.223
    INFO:tensorflow:Step 2 per-step time 8.795s loss=8.062
       (中略)
    INFO:tensorflow:Step 20 per-step time 9.553s loss=4.466
--> INFO:tensorflow:Avg per-step time 9.012s Avg per-step batch 0.222
```

FX700(2.0GHz)の場合、
`run1proc.sh` なら 約0.22 batch/sec,
`run1node.sh` なら 約0.26 batch/sec 程度出ていれば正しく動作しています。

なお、`run1node.sh` では各プロセスが結果を出力しますが、batch/sec は全プロセスのバッチ数を元に計算されます。
値は厳密に一致しませんが、これは実行時間がプロセスごとに管理されているためです。

````
    INFO:tensorflow:Step 19 per-step time 15.236s loss=4.568
    INFO:tensorflow:Step 20 per-step time 14.750s loss=4.464
--> INFO:tensorflow:Avg per-step time 15.018s Avg per-step batch 0.266
    INFO:tensorflow:Step 20 per-step time 14.718s loss=4.543
--> INFO:tensorflow:Avg per-step time 15.024s Avg per-step batch 0.266
````

## 4. トラブルシューティング

### 04_make_venv.sh で numpy 作成中にエラー
- _ctype のエラーが出る場合は libffi-devel が不足していますので`yum install`してください。
- Fortran が見つからない場合は `yum gcc-gfortran` してください。

## 5. ソフトウェア版数一覧

主要なソフトウェアの版数は以下の通りです。

|ソフトウェア名|版数)リリース日)|ライセンス|備考|
|-|-|-|-|
|Python|3.9.x (2021/10/4またはそれ以降)|GPL|'x'はインストール時点により異なる (3.9ブランチの最新を使用) |
|TensorFlow|2.11.0 (2022/11/16) |Apache 2.0| |
|bazel|5.3.0 (2022/08/23)|Apache 2.0| |
|oneDNN|v2.7.0 (2022/09/28) |Apache 2.0| |
|BatchedBlas|1.0 (2021/2/9) |BSD-3| |
|Horovod|0.26.1 (2022/10/14) |Apache 2.0 | |
|NumPy|1.22.x (2021/12/30 またはそれ以降)|BSD-3 |'x'はインストール時点により異なる (1.22ブランチの最新を使用) |
|SciPy|1.7.x (2021/6/19 またはそれ以降)|BSD-3 |'x'はインストール時点により異なる (1.7ブランチの最新を使用) |

上記以外のモジュールも、基本的にインストール時の最新版を使用します。

### pip3 list

インストールスクリプトを実行すると、`pip3_list.txt` というファイルが生成されます。
以下はTensorFlow本体とすべてのサンプルモデルをインストールし終えた時点の内容です (2023/3/18時点)。
モジュール版数はインストール日時によって変わることがあるのでご注意ください。

```
Package                 Version
----------------------- --------------------
absl-py                      1.4.0
astunparse                   1.6.3
beniget                      0.4.1
cachetools                   5.3.0
certifi                      2022.12.7
cffi                         1.15.1
charset-normalizer           3.1.0
cloudpickle                  2.2.1
Cython                       0.29.33
flatbuffers                  23.3.3
future                       0.18.3
gast                         0.4.0
google-auth                  2.16.2
google-auth-oauthlib         0.4.6
google-pasta                 0.2.0
grpcio                       1.51.3
h5py                         3.8.0
horovod                      0.26.1
idna                         3.4
importlib-metadata           6.0.0
keras                        2.11.0
libclang                     15.0.6.1
Markdown                     3.4.1
MarkupSafe                   2.1.2
numpy                        1.22.4
oauthlib                     3.2.2
opt-einsum                   3.3.0
packaging                    23.0
pip                          23.0.1
ply                          3.11
protobuf                     3.19.6
psutil                       5.9.4
pyasn1                       0.4.8
pyasn1-modules               0.2.8
pybind11                     2.10.4
pycparser                    2.21
pythran                      0.12.1
PyYAML                       6.0
requests                     2.28.2
requests-oauthlib            1.3.1
rsa                          4.9
SciPy                        1.7.3
setuptools                   67.6.0
six                          1.16.0
tensorboard                  2.11.2
tensorboard-data-server      0.6.1
tensorboard-plugin-wit       1.8.1
tensorflow                   2.11.0
tensorflow-estimator         2.11.0
tensorflow-io-gcs-filesystem 0.31.0
termcolor                    2.2.0
typing_extensions            4.5.0
urllib3                      1.26.15
Werkzeug                     2.2.3
wheel                        0.40.0
wrapt                        1.15.0
zipp                         3.15.0
```

## Copyright
  Copyright RIKEN, Japan 2021-2023  
  Copyright FUJITSU LIMITED 2021-2023
