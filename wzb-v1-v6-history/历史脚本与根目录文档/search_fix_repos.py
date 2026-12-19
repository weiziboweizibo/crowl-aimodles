from huggingface_hub import HfApi

api = HfApi()

print("=" * 80)
print("🔍 搜索正确的数据集repo ID")
print("=" * 80)

datasets_to_search = [
    ("codeparrot", "CodeParrot代码数据集"),
    ("apps codegen", "APPS代码生成测试集"),
    ("cantonese asr", "粤语ASR数据集"),
    ("humaneval", "HumanEval代码测试"),
    ("refine code", "RefineCode代码修正"),
    ("codealpaca", "CodeAlpaca代码指令"),
]

for keyword, desc in datasets_to_search:
    print(f"\n{'='*80}")
    print(f"搜索: {keyword} ({desc})")
    print("-" * 80)
    try:
        results = list(api.list_datasets(
            search=keyword,
            limit=10,
            sort="downloads"
        ))
        if results:
            for i, ds in enumerate(results[:5], 1):
                print(f"  {i}. {ds.id} (downloads: {ds.downloads:,})")
        else:
            print("  未找到结果")
    except Exception as e:
        print(f"  错误: {e}")

print("\n" + "=" * 80)
print("✅ 搜索完成")
print("=" * 80)
