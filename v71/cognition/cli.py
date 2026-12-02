"""CLI for the V71 stage-evolving cognition loop."""
import argparse,os
from v71.cognition.orchestrator import CognitionOrchestrator,OpenAICompatibleClient
def main(argv=None):
 p=argparse.ArgumentParser(prog="v71-cognition")
 p.add_argument("--endpoint",default=os.getenv("V71_LLM_ENDPOINT","http://127.0.0.1:8080/v1"))
 p.add_argument("--model",default=os.getenv("V71_LLM_MODEL","local-model"))
 p.add_argument("--ledger",default=os.getenv("V71_LEDGER","v71_runs/cognition_memory.json"))
 p.add_argument("--object",default="default-object")
 p.add_argument("--language",choices=("zh","en","ja","und"),default="zh")
 p.add_argument("--text",required=True)
 a=p.parse_args(argv)
 svc=CognitionOrchestrator(OpenAICompatibleClient(a.endpoint,a.model),a.ledger)
 s=svc.observe(a.object,a.text,a.language)
 print("V71 阶段演化完成")
 print(f"对象：{s.object_id} | 阶段：{s.stage_index+1} | ID：{s.stage_id}")
 print("象（观察）：","；".join(s.xiang.observations))
 print("数（量化）：",s.shu.values)
 print("理（暂定判断）：",s.li.judgment)
 print("历史阶段已追加保存：",a.ledger)
 return 0
if __name__=="__main__": raise SystemExit(main())
