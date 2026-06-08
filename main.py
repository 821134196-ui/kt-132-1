import os
import sys
import json
import argparse

from config import load_config
from template_manager import (
    TemplateDefinition, FieldDefinition, BoundingBox,
    FieldType, ValidationRule,
)
from pipeline import OCRFormPipeline


def create_sample_template(output_dir: str) -> str:
    template = TemplateDefinition(
        name="员工信息登记表",
        description="员工基础信息登记表示例模板",
        version="1.0",
    )

    template.anchor_points = [
        {"src_x": 50, "src_y": 50, "ref_width": 1240, "ref_height": 1754},
        {"src_x": 1190, "src_y": 50},
        {"src_x": 1190, "src_y": 1704},
        {"src_x": 50, "src_y": 1704},
    ]

    template.add_field(FieldDefinition(
        name="填写日期",
        field_type=FieldType.DATE,
        bbox=BoundingBox(x=100, y=100, width=150, height=30),
        description="表单填写日期",
        validation=ValidationRule(required=True),
    ))

    template.add_field(FieldDefinition(
        name="姓名",
        field_type=FieldType.TEXT,
        bbox=BoundingBox(x=100, y=160, width=200, height=30),
        description="员工姓名",
        validation=ValidationRule(required=True, min_length=2, max_length=50),
    ))

    template.add_field(FieldDefinition(
        name="手机号码",
        field_type=FieldType.PHONE,
        bbox=BoundingBox(x=100, y=220, width=180, height=30),
        description="联系电话",
        validation=ValidationRule(required=True),
    ))

    template.add_field(FieldDefinition(
        name="电子邮箱",
        field_type=FieldType.EMAIL,
        bbox=BoundingBox(x=100, y=280, width=300, height=30),
        description="工作邮箱",
        validation=ValidationRule(required=True),
    ))

    template.add_field(FieldDefinition(
        name="月薪",
        field_type=FieldType.NUMBER,
        bbox=BoundingBox(x=100, y=340, width=150, height=30),
        description="税前月薪（元）",
        validation=ValidationRule(required=True, min_value=0, max_value=1000000),
    ))

    template.add_field(FieldDefinition(
        name="备注",
        field_type=FieldType.TEXT,
        bbox=BoundingBox(x=100, y=400, width=500, height=80),
        description="其他备注信息",
        validation=ValidationRule(required=False, max_length=500),
    ))

    template.add_field(FieldDefinition(
        name="已签署",
        field_type=FieldType.CHECKBOX,
        bbox=BoundingBox(x=100, y=500, width=30, height=30),
        description="确认签署勾选框",
        validation=ValidationRule(required=True),
    ))

    pipeline = OCRFormPipeline()
    path = pipeline.save_template(template)
    print(f"Created sample template: {path}")
    print(f"Template contains {len(template.fields)} fields")
    return path


def cmd_list_templates(args) -> int:
    pipeline = OCRFormPipeline()
    templates = pipeline.list_templates()
    if not templates:
        print("No templates found.")
        print("Run 'python -m kt-132-1 init' to create a sample template.")
        return 0

    print(f"Found {len(templates)} template(s):")
    for t in templates:
        print(f"  - [{t['template_id']}] {t['name']} "
              f"(v{t['version']}, {t['field_count']} fields)")
        if t.get("description"):
            print(f"      {t['description']}")
    return 0


def cmd_init(args) -> int:
    cfg = load_config()
    create_sample_template(cfg.templates_dir)
    print(f"\nOutput directory: {cfg.output_dir}")
    print(f"Templates directory: {cfg.templates_dir}")
    return 0


def cmd_process(args) -> int:
    pipeline = OCRFormPipeline()

    if not os.path.exists(args.input):
        print(f"Error: Input path not found: {args.input}")
        return 1

    template = pipeline.load_template(args.template)
    if template is None:
        print(f"Error: Template not found: {args.template}")
        print("Available templates:")
        for t in pipeline.list_templates():
            print(f"  - {t['name']}")
        return 1

    if os.path.isdir(args.input):
        print(f"Processing directory: {args.input}")
        print(f"Using template: {args.template}")
        print()
        batch = pipeline.process_directory(
            args.input, args.template,
            recursive=not args.no_recursive,
            output_prefix=args.output_prefix,
            export_csv=not args.no_csv,
            export_json=not args.no_json,
            export_review=not args.no_review,
        )
        print()
        print(f"Batch complete: {batch.success_count}/{batch.total_count} succeeded "
              f"({batch.success_rate:.1%}), duration: {batch.duration:.2f}s")
        if batch.review_queue:
            print(f"Pending review items: {batch.review_queue.pending_count}")
    else:
        print(f"Processing single file: {args.input}")
        print(f"Using template: {args.template}")
        result = pipeline.process_single(args.input, args.template)
        print()
        print(json.dumps(result, ensure_ascii=False, indent=2))

    return 0


def cmd_process_batch(args) -> int:
    pipeline = OCRFormPipeline()

    try:
        with open(args.map_file, "r", encoding="utf-8") as f:
            template_map = json.load(f)
    except Exception as e:
        print(f"Error reading template map: {e}")
        return 1

    print(f"Processing with template map: {len(template_map)} template(s)")
    batch = pipeline.batch_processor.process_batch_with_template_map(template_map)

    prefix = os.path.join(pipeline.config.output_dir, args.output_prefix)
    from .batch_processor import ResultExporter

    csv_path = ResultExporter.export_csv(batch, f"{prefix}.csv")
    json_path = ResultExporter.export_json(batch, f"{prefix}.json")
    print(f"Exported CSV: {csv_path}")
    print(f"Exported JSON: {json_path}")
    print(f"Batch: {batch.success_count}/{batch.total_count} succeeded")
    return 0


def cmd_review(args) -> int:
    pipeline = OCRFormPipeline()
    rq = pipeline.get_review_queue()

    if args.export:
        out = pipeline.export_review_queue(args.export, fmt=args.format)
        print(f"Exported review queue to: {out}")
        print(f"Total items: {rq.pending_count} pending, {rq.reviewed_count} reviewed")
        return 0

    if args.mark and args.value:
        ok = rq.mark_reviewed(args.mark, args.value, reviewer=args.reviewer or "cli", notes=args.notes or "")
        if ok:
            print(f"Marked {args.mark} as reviewed.")
        else:
            print(f"Review item not found: {args.mark}")
            return 1
        return 0

    pending = rq.get_pending()
    reviewed = rq.get_reviewed()
    print(f"Review Queue: {len(pending)} pending, {len(reviewed)} reviewed")
    print()
    if args.all:
        items = rq.items
    else:
        items = pending

    if not items:
        print("No items to display.")
        return 0

    for item in items:
        status = "REVIEWED" if item.reviewed else "PENDING"
        print(f"[{status}] {item.review_id}")
        print(f"  Document: {os.path.basename(item.document_path)}")
        print(f"  Template: {item.template_name}")
        print(f"  Field: {item.field_name}")
        print(f"  Current value: {item.current_value!r} (confidence: {item.confidence:.2f})")
        print(f"  Reason: {item.reason}")
        if item.reviewed:
            print(f"  Resolved value: {item.resolved_value!r} (by {item.reviewed_by})")
        print()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr-form-pipeline",
        description="OCR 表单识别与字段映射流水线",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    sub = subparsers.add_parser("init", help="初始化项目并创建示例模板")
    sub.set_defaults(func=cmd_init)

    sub = subparsers.add_parser("templates", help="列出已保存的模板")
    sub.set_defaults(func=cmd_list_templates)

    sub = subparsers.add_parser("process", help="处理单张图片或整个文件夹")
    sub.add_argument("input", help="图片路径或文件夹路径")
    sub.add_argument("-t", "--template", required=True, help="模板名称或ID")
    sub.add_argument("--no-recursive", action="store_true", help="不递归处理子文件夹")
    sub.add_argument("--output-prefix", default="batch_result", help="输出文件前缀")
    sub.add_argument("--no-csv", action="store_true", help="不导出CSV")
    sub.add_argument("--no-json", action="store_true", help="不导出JSON")
    sub.add_argument("--no-review", action="store_true", help="不导出复核队列")
    sub.set_defaults(func=cmd_process)

    sub = subparsers.add_parser("process-batch", help="使用模板映射文件批量处理")
    sub.add_argument("map_file", help="JSON映射文件: {\"模板名\": [\"图片路径1\", ...]}")
    sub.add_argument("--output-prefix", default="mapped_batch", help="输出文件前缀")
    sub.set_defaults(func=cmd_process_batch)

    sub = subparsers.add_parser("review", help="管理人工复核队列")
    sub.add_argument("--all", action="store_true", help="显示所有（含已复核）")
    sub.add_argument("--export", metavar="PATH", help="导出复核队列到文件")
    sub.add_argument("--format", choices=["csv", "json"], default="csv", help="导出格式")
    sub.add_argument("--mark", metavar="REVIEW_ID", help="标记指定ID为已复核")
    sub.add_argument("--value", help="复核后的正确值（配合 --mark 使用）")
    sub.add_argument("--reviewer", default="cli", help="复核人标识")
    sub.add_argument("--notes", help="复核备注")
    sub.set_defaults(func=cmd_review)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
