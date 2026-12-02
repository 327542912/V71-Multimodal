"""Model-assisted perception with V71-owned append-only stage evolution."""
from __future__ import annotations
import json, os, tempfile, urllib.error, urllib.request
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from v71.core.engine import V71Engine
from v71.core.state import Evidence, LiState, ObjectHistory, ShuState, Stage, XiangState

class ModelEndpointError(RuntimeError): pass

class OpenAICompatibleClient:
    def __init__(self, base_url="http://127.0.0.1:8080/v1", model="local-model", timeout=600):
        self.base_url, self.model, self.timeout = base_url.rstrip("/"), model, timeout

    def extract(self, text: str, language: str = "zh") -> dict[str, Any]:
        schema = {"observations":["observable facts"],"relations":["relationships"],
                  "quantities":{"name":0.0},"hypotheses":["provisional explanations"],
                  "counterevidence":["evidence against a hypothesis"],"confidence":0.0}
        system = ("You are V71's structured perception component. Return ONLY one valid JSON object "
                  "matching this schema: "+json.dumps(schema,ensure_ascii=False)+
                  ". Separate observations from hypotheses. Do not decide final truth. Preserve uncertainty.")
        payload = {"model":self.model,"messages":[{"role":"system","content":system},
                   {"role":"user","content":"language="+language+"\nInput:\n"+text}],
                   "temperature":0.1,"max_tokens":700,
                   "chat_template_kwargs":{"enable_thinking":False}}
        req=urllib.request.Request(self.base_url+"/chat/completions",
             data=json.dumps(payload,ensure_ascii=False).encode(),
             headers={"Content-Type":"application/json"},method="POST")
        try:
            with urllib.request.urlopen(req,timeout=self.timeout) as response:
                result=json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError,TimeoutError,json.JSONDecodeError) as exc:
            raise ModelEndpointError("本地模型接口请求失败："+str(exc)) from exc
        choices=result.get("choices") or []
        msg=choices[0].get("message",{}) if choices else {}
        content=msg.get("content")
        if not isinstance(content,str) or not content.strip():
            raise ModelEndpointError("模型没有返回正式 content。请关闭 thinking 或检查 llama-server reasoning/template；V71 不会把 reasoning_content 当答案。")
        a,b=content.find("{"),content.rfind("}")
        if a<0 or b<=a: raise ModelEndpointError("模型没有返回有效 JSON。")
        try: data=json.loads(content[a:b+1])
        except json.JSONDecodeError as exc: raise ModelEndpointError("模型 JSON 解析失败："+str(exc)) from exc
        if not isinstance(data,dict): raise ModelEndpointError("结构化感知结果必须是 JSON 对象。")
        return data

class CognitionOrchestrator:
    def __init__(self,client:OpenAICompatibleClient,ledger_path="v71_runs/cognition_memory.json"):
        self.client,self.ledger_path=client,Path(ledger_path).expanduser()
        self.engine=V71Engine()
        self._load()

    @staticmethod
    def _stage(raw):
        ev=tuple(Evidence(**x) for x in raw.get("evidence",[]))
        return Stage(object_id=raw["object_id"],stage_index=raw["stage_index"],
          parent_stage_id=raw.get("parent_stage_id"),stage_id=raw["stage_id"],evidence=ev,
          xiang=XiangState(**raw.get("xiang",{})),shu=ShuState(**raw.get("shu",{})),
          li=LiState(**raw.get("li",{})),branch_ids=tuple(raw.get("branch_ids",())),
          created_at=raw["created_at"])

    def _load(self):
        if not self.ledger_path.is_file(): return
        data=json.loads(self.ledger_path.read_text(encoding="utf-8"))
        for oid,raw in data.get("objects",{}).items():
            h=self.engine.histories.setdefault(oid,ObjectHistory(oid))
            h.stages=[self._stage(x) for x in raw.get("stages",[])]
            h.branches={k:[self._stage(x) for x in v] for k,v in raw.get("branches",{}).items()}

    def _save(self):
        objects={}
        for oid,h in self.engine.histories.items():
            objects[oid]={"stages":[asdict(x) for x in h.stages],
                          "branches":{k:[asdict(x) for x in v] for k,v in h.branches.items()}}
        payload=json.dumps({"schema":1,"objects":objects},ensure_ascii=False,indent=2)
        self.ledger_path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix=self.ledger_path.name+".",dir=str(self.ledger_path.parent))
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as f:
                f.write(payload); f.flush(); os.fsync(f.fileno())
            os.replace(tmp,self.ledger_path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)

    def observe(self,object_id:str,text:str,language="zh")->Stage:
        if not text.strip(): raise ValueError("输入内容不能为空")
        parsed=self.client.extract(text,language)
        try: confidence=max(0.0,min(1.0,float(parsed.get("confidence",0.5))))
        except (TypeError,ValueError): confidence=0.5
        obs=parsed.get("observations") or [text]
        rel=parsed.get("relations") or []
        qty=parsed.get("quantities") or {}
        hyp=parsed.get("hypotheses") or []
        counter=parsed.get("counterevidence") or []
        ev=Evidence(content=text,language=language,source="local-llm-structured-perception",
          confidence=confidence,metadata={"observations":obs,"relations":rel,"quantities":qty,
          "hypotheses":hyp,"counterevidence":counter})
        stage=self.engine.ingest(object_id,ev)

        # Xiang: accumulated observations and relations.
        all_obs=[]; all_rel=[]; all_hyp=[]; all_counter=[]; all_qty={}
        for item in stage.evidence:
            m=item.metadata or {}
            all_obs.extend(m.get("observations",[item.content])); all_rel.extend(m.get("relations",[]))
            all_hyp.extend(m.get("hypotheses",[])); all_counter.extend(m.get("counterevidence",[]))
            for k,v in (m.get("quantities") or {}).items():
                try: all_qty[str(k)]=float(v)
                except (TypeError,ValueError): pass
        xiang=XiangState(observations=tuple(dict.fromkeys(str(x) for x in all_obs)),
          evidence_ids=stage.xiang.evidence_ids,features={**stage.xiang.features,
          "relations":list(dict.fromkeys(map(str,all_rel))),
          "hypotheses":list(dict.fromkeys(map(str,all_hyp))),
          "counterevidence":list(dict.fromkeys(map(str,all_counter)))})
        # Shu: numerical observations plus evidence statistics.
        vals=dict(stage.shu.values); vals.update({"quantity:"+k:v for k,v in all_qty.items()})
        shu=ShuState(values=vals,evidence_count=stage.shu.evidence_count)
        # Li: provisional, evidence-linked synthesis; counterevidence is never discarded.
        judgment="；".join(dict.fromkeys(map(str,all_hyp))) or "暂定判断：证据仍在累积，暂不作确定结论"
        if all_counter: judgment+="；待解释的反证："+"；".join(dict.fromkeys(map(str,all_counter)))
        rationale=tuple([("观察："+str(x)) for x in dict.fromkeys(all_obs)]+
                        [("关系："+str(x)) for x in dict.fromkeys(all_rel)]+
                        [("反证："+str(x)) for x in dict.fromkeys(all_counter)])
        enriched=replace(stage,xiang=xiang,shu=shu,li=LiState(judgment,confidence,rationale))
        self.engine.histories[object_id].stages[-1]=enriched
        self._save()
        return enriched
