# 系统架构图

## PlantUML 代码

复制到 https://www.plantuml.com/plantuml/uml/ 渲染。

```plantuml
@startuml
skinparam linetype ortho
skinparam packageStyle rectangle
skinparam defaultFontSize 12
skinparam package {
  BorderColor #2C3E50
  FontColor #FFFFFF
  FontSize 14
  FontStyle bold
  BorderThickness 2
  Padding 20
}
skinparam rectangle {
  FontColor #FFFFFF
  FontSize 11
  FontStyle bold
}

' ===== 表现层 =====
package "表现层 · 5 步骤" as P_STEPS #34495E {
  rectangle "Step1\n日志输入" as S1 #34495E
  rectangle "Step2\nDrain解析" as S2 #34495E
  rectangle "Step3\n模型训练" as S3 #34495E
  rectangle "Step4\n异常检测" as S4 #34495E
  rectangle "Step5\n结果验证" as S5 #34495E
}

' ===== 数据层 =====
package "数据层 · DataManager" as P_DATA #9B59B6 {
  rectangle "raw_logs" as RAW #9B59B6
  rectangle "parsed_logs" as PARSED #9B59B6
  rectangle "detection_results" as RESULT #9B59B6
}

' ===== 核心模块 =====
package "核心模块" as P_CORE #1ABC9C {
  rectangle "DrainParser" as DP #1ABC9C
  rectangle "LogVectorizer" as VZ #1ABC9C
  rectangle "detect_anomalies" as DT #1ABC9C
  rectangle "Evaluator" as EV #1ABC9C
}

' ===== 算法 + 持久化 =====
package "算法层 + 持久化" as P_ALGO #3498DB {
  rectangle "BaseAlgorithm\n10种算法" as BASE #3498DB
  rectangle "模型文件\nPickle+JSON" as MODEL #E67E22
}

' ===== 跨层连接 =====
S1 --> RAW : 写入
RAW --> S2 : 读取
S2 --> DP : 调用
DP --> PARSED : 写入
PARSED --> S3 : 读取
S3 --> VZ : 调用
VZ --> BASE
BASE --> MODEL : 保存
MODEL --> S4 : 加载
PARSED --> S4 : 读取
S4 --> DT : 调用
DT --> RESULT : 写入
S4 --> EV : 阈值搜索
RESULT --> S5 : 读取
S5 --> EV : 调用
EV --> RESULT : 更新阈值

@enduml
```
