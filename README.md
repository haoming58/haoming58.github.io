# haoming58.github.io

基于 [al-folio](https://github.com/alshedivat/al-folio) 的 Jekyll 站点。推送到 `main` 后由 `.github/workflows/deploy.yml` 构建并发布。

## 本地预览（Windows）

```powershell
winget install RubyInstallerTeam.RubyWithDevKit.3.2   # 与 CI 同版本
bundle install
ruby bin/check-site.rb
bundle exec jekyll serve --livereload
```

## 写笔记

在 `_notes/<分类>/` 下新建 `.md`。如果复制别的笔记的 front matter，`title`、`description`、`tags`、`permalink`、`redirect_from` 都要改成本篇的。

格式规则都由 `bin/check-site.rb` 检查，比如必填字段、permalink 唯一且为 ASCII、图片路径存在、Liquid 误用。CI 在构建前运行它，不通过就不部署，报错信息里写了怎么改。

## 部署

仓库 Settings → Pages → Source 必须设为 **GitHub Actions**。这是仓库设置，代码里检查不到。
