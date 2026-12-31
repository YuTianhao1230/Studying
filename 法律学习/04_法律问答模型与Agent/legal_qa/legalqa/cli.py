from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from .agent import Agent
from .corpus import Corpus, build_snapshot
from .retrieval import Retriever

ROOT = Path(__file__).resolve().parents[3]


def configured_agent(args):
    corpus = Corpus(args.db, args.root)
    model, dense, reranker = None, None, None
    if args.model_config:
        from .models import BGEDense, BGEReranker, LocalQwen, OpenAIChat
        config = json.loads(args.model_config.read_text())
        generation = config.get("generation", {"provider": "none"})
        provider = generation.get("provider", "none")
        if provider == "openai":
            model = OpenAIChat(generation["base_url"], generation["model"], generation.get("allow_remote", False))
        elif provider == "local_qwen":
            model = LocalQwen(generation["path"], generation.get("revision"), generation.get("device", "cpu"))
        elif provider != "none":
            raise ValueError("unknown_generation_provider")
        if config.get("dense"):
            dense = BGEDense(**config["dense"])
        if config.get("reranker"):
            reranker = BGEReranker(**config["reranker"])
    return Agent(corpus, Retriever(corpus, dense, reranker), model)


def main():
    parser = ArgumentParser(description="Official-source legal QA prototype")
    parser.add_argument("--root", type=Path, default=ROOT, help="法律学习 root")
    parser.add_argument("--db", type=Path, default=Path("runtime/corpus.sqlite"))
    parser.add_argument("--model-config", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Create a new immutable snapshot")
    build.add_argument("--convert-doc", action="store_true", help="Enable maintenance-only LibreOffice DOC conversion")
    build.add_argument("--antiword", type=Path, help="Use this maintenance-only antiword executable for DOC parsing")
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--facts-file", type=Path)
    ask.add_argument("--topic", choices=("labor", "rental", "consumer", "loan"))
    server = commands.add_parser("serve")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8765)
    commands.add_parser("inspect")
    audit = commands.add_parser("check-data")
    for split in ("train", "dev", "blind"):
        audit.add_argument("--"+split, type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "build":
            result = build_snapshot(args.root, args.db, args.convert_doc, args.antiword)
        elif args.command == "inspect":
            result = Corpus(args.db, args.root).report
        elif args.command == "check-data":
            from .training import audit_data
            result = audit_data(Corpus(args.db, args.root), args.train, args.dev, args.blind)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["passed"] else 1
        else:
            agent = configured_agent(args)
            if args.command == "serve":
                from .service import serve
                serve(agent, args.host, args.port)
                return 0
            facts = json.loads(args.facts_file.read_text()) if args.facts_file else {}
            result = agent.ask({"question": args.question, "facts": facts, "topic": args.topic})
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
