# GitHub Classroom Guide

## Cách nhận bài tập

1. Nhấn vào link bài tập từ GitHub Classroom mà giảng viên cung cấp.
2. Chấp nhận bài tập (Accept assignment).
3. GitHub sẽ tạo một repo riêng cho bạn.

## Clone repo về máy

```bash
git clone <student-repo-url>
cd csc4005_lab6_onnx_consistency_benchmark_starter
```

## Nộp bài

```bash
git add .
git commit -m "Lab 6: ONNX export, consistency test, benchmark"
git push origin main
```

## Lưu ý

- Không commit file lớn (`.pt`, `.onnx`, dataset) lên GitHub.
- Lưu file lớn ở Google Drive/OneDrive và ghi link trong báo cáo.
- Kiểm tra `.gitignore` trước khi push.
