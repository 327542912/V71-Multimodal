"""CLI for V71 stage-evolving cognition."""
import argparse
import os

from v71.cognition.orchestrator import CognitionOrchestrator, OpenAICompatibleClient


def main(argv=None):
    parser = argparse.ArgumentParser(prog="v71-evolve")
    parser.add_argument("input_text", nargs="?", help="新观察或证据（可使用位置参数）")
    parser.add_argument("object_id", nargs="?", help="对象 ID；默认 default-object")
    parser.add_argument("--text", dest="text_option", help="新观察或证据（兼容旧参数）")
    parser.add_argument("--object", dest="object_option", help="对象 ID（兼容旧参数）")
    parser.add_argument("--endpoint", default=os.getenv("V71_LLM_ENDPOINT", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--model", default=os.getenv("V71_LLM_MODEL", "local-model"))
    parser.add_argument("--ledger", default=os.getenv("V71_LEDGER", "v71_runs/cognition_memory.json"))
    parser.add_argument("--language", choices=("zh", "en", "ja", "und"), default="zh")
    args = parser.parse_args(argv)

    text = args.text_option or args.input_text
    object_id = args.object_option or args.object_id or "default-object"
    if not text:
        parser.error("必须提供输入文本：v71-evolve \"新证据\" object-001")
    service = CognitionOrchestrator(
        OpenAICompatibleClient(args.endpoint, args.model), args.ledger
    )
    stage = service.observe(object_id, text, args.language)
    print("V71 阶段演化完成")
    print(f"对象：{stage.object_id} | 阶段：{stage.stage_index + 1} | ID：{stage.stage_id}")
    print("象（观察）：", "；".join(stage.xiang.observations))
    print("数（量化）：", stage.shu.values)
    print("理（暂定判断）：", stage.li.judgment)
    print("冲突分支：", "已保留 " + "、".join(stage.branch_ids) if stage.branch_ids else "无（正常演化）")
    print("历史阶段已追加保存：", args.ledger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
