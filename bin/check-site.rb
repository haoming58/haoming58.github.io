#!/usr/bin/env ruby
# frozen_string_literal: true

# Pre-build invariant checks. Every check guards a bug that once shipped on
# this site; the commit that fixed it is named in the check's message.
# Pure stdlib (Psych is the YAML parser Jekyll itself uses), no gems needed.
#
#   ruby bin/check-site.rb      # exit 1 if any error, warnings never fail

require "yaml"
require "date"

ROOT = File.expand_path("..", __dir__)
Dir.chdir(ROOT)

FRONT_MATTER = /\A(---\s*\n.*?\n?)^((---|\.\.\.)\s*$\n?)/m
RAW_BLOCK = /\{%-?\s*raw\s*-?%\}.*?\{%-?\s*endraw\s*-?%\}/m
LIQUID_ASSET = /\{\{\s*'([^']+)'\s*\|\s*relative_url\s*\}\}/
NOTE_REQUIRED_KEYS = %w[layout title category permalink].freeze
MEDIA_DIRS = %w[assets/video assets/audio assets/plotly assets/img/notes].freeze
REFERENCE_SOURCES = %w[_notes _pages _layouts _includes _data _posts _projects _news _books _config.yml].freeze

@errors = []
@warnings = []
def error(where, msg) = @errors << "#{where}: #{msg}"
def warn_(where, msg) = @warnings << "#{where}: #{msg}"

# "BOM|UTF-8" is how Jekyll reads sources: a leading BOM is dropped.
def read(path) = File.read(path, encoding: "BOM|UTF-8").gsub("\r\n", "\n")
def line_of(text, offset) = text[0, offset].count("\n") + 1
def percent_decode(s) = s.gsub(/%\h\h/) { |m| m[1..].hex.chr }.force_encoding("UTF-8")

CONFIG = YAML.safe_load(read("_config.yml"), permitted_classes: [Date, Time], aliases: true)
EXCLUDE = Array(CONFIG["exclude"]).map { |e| e.chomp("/") }

# Jekyll's EntryFilter: an entry is skipped when its relative path or its
# basename starts with . _ # ~ , or when it is in `exclude`.
# `rel` is relative to the collection (or site) root, `src` to the site root.
# Exclude patterns are matched like Jekyll does: fnmatch without
# FNM_PATHNAME, so `*` also crosses `/`.
def jekyll_skips?(rel, src = rel)
  special = /\A[._#~]/
  rel.match?(special) || File.basename(rel).match?(special) ||
    EXCLUDE.any? { |e| src == e || src.start_with?("#{e}/") || File.fnmatch?(e, src, File::FNM_DOTMATCH) }
end

# Returns [front_matter_hash, body, body_line_offset] or nil when the file
# has no front matter. Raises Psych::SyntaxError on broken YAML.
def split_front_matter(text)
  m = FRONT_MATTER.match(text) or return nil
  fm = YAML.safe_load(m[1], permitted_classes: [Date, Time]) || {}
  [fm, m.post_match, m[0].count("\n")]
end

# Resolve an <img> / ![]() src against the page URL the way a browser does,
# then map the URL to the source file Jekyll would serve there.
def resolve_asset(page_url, src)
  return Regexp.last_match(1) if src =~ /\A#{LIQUID_ASSET}\z/o
  return nil if src.match?(%r{\A(?:[a-z][a-z0-9+.-]*:|//|#)}i) || src.match?(/\{[{%]/)

  path = percent_decode(src.sub(/[?#].*\z/, ""))
  return path if path.start_with?("/")

  segs = page_url.split("/").reject(&:empty?)
  segs.pop unless page_url.end_with?("/")
  path.split("/").each do |s|
    case s
    when ".." then segs.pop
    when ".", "" then nil
    else segs << s
    end
  end
  "/#{segs.join('/')}"
end

def served_file?(url)
  rel = url.delete_prefix("/")
  File.file?(rel) || File.file?(rel.sub(%r{\Anotes/}, "_notes/"))
end

def text_file?(path)
  File.file?(path) && !File.binread(path, 8000).to_s.include?("\0")
end

# ---------------------------------------------------------------- documents

# FNM_DOTMATCH: Jekyll reads dot-directories such as .ipynb_checkpoints/.
notes = Dir.glob("_notes/**/*.md", File::FNM_DOTMATCH).reject { |p| jekyll_skips?(p.delete_prefix("_notes/"), p) }
pages = Dir.glob("_pages/**/*.{md,html,liquid}") +
        Dir.glob("*.{md,html}").reject { |p| jekyll_skips?(p) }

docs = {} # path => [front_matter, body, body_line_offset]
(notes + pages).sort.each do |path|
  text = read(path)
  parsed = split_front_matter(text)
  if parsed.nil?
    # A root .md without front matter is copied to the site verbatim.
    if notes.include?(path) || (path.end_with?(".md") && !path.include?("/"))
      error(path, "no front matter, so Jekyll publishes the raw file; add front matter or list it under `exclude:` in _config.yml")
    end
    next
  end
  docs[path] = parsed
rescue Psych::SyntaxError => e
  error(path, "front matter is not valid YAML (#{e.problem} at line #{e.line}) — see 6fdd734")
end

# ------------------------------------------------- front matter + URL space

claimed = Hash.new { |h, k| h[k] = [] } # url => ["path (permalink)", ...]
any_redirect = false

docs.each do |path, (fm, _body, _off)|
  if notes.include?(path)
    missing = NOTE_REQUIRED_KEYS.reject { |k| fm[k].is_a?(String) && !fm[k].strip.empty? }
    error(path, "front matter missing #{missing.join(', ')} — see 6fdd734") unless missing.empty?
    layout = fm["layout"]
    if layout.is_a?(String) && Dir.glob("_layouts/#{layout}.{html,liquid}").empty?
      error(path, "layout `#{layout}` does not exist in _layouts/")
    end
  end

  if (permalink = fm["permalink"])
    if !permalink.is_a?(String) || !permalink.start_with?("/") || !permalink.match?(%r{(/|\.html|\.xml|\.txt|\.json)\z})
      error(path, "permalink #{permalink.inspect} must start with / and end with / — see DEPLOYMENT_GUIDE problem 2")
    elsif !permalink.ascii_only?
      error(path, "permalink #{permalink} is not ASCII; keep the Chinese URL in redirect_from instead — see 612557e")
    else
      claimed[permalink] << "#{path} (permalink)"
    end
  end

  Array(fm["redirect_from"]).each do |from|
    any_redirect = true
    if !from.is_a?(String) || !from.start_with?("/")
      error(path, "redirect_from #{from.inspect} must be a path starting with /")
    elsif from == "/"
      error(path, "redirect_from `/` replaces the homepage with a redirect — see 5763c85")
    else
      claimed[from] << "#{path} (redirect_from)"
    end
  end
end

claimed.each do |url, owners|
  next if owners.size < 2

  error(url, "claimed by #{owners.size} files, only one survives the build — see 1c8d89d:\n    #{owners.join("\n    ")}")
end

if any_redirect
  error("Gemfile", "redirect_from is used but gem jekyll-redirect-from is missing — see 612557e") unless read("Gemfile").match?(/^\s*gem\s+['"]jekyll-redirect-from['"]/)
  error("_config.yml", "redirect_from is used but plugin jekyll-redirect-from is not enabled — see 612557e") unless Array(CONFIG["plugins"]).include?("jekyll-redirect-from")
end

# ------------------------------------------------------- note bodies (Liquid)

docs.each do |path, (fm, body, offset)|
  next unless notes.include?(path)

  # Blank out {% raw %} blocks but keep newlines so line numbers stay right.
  masked = body.gsub(RAW_BLOCK) { |m| m.gsub(/[^\n]/, " ") }
  at = ->(i) { "#{path}:#{offset + line_of(masked, i)}" }

  masked.to_enum(:scan, /\{%-?\s*(\w*)/).each do
    m = Regexp.last_match
    error(at[m.begin(0)], "Liquid tag `{% #{m[1]}` in a note; use {{ '/path' | relative_url }} for assets, or wrap code in {% raw %}…{% endraw %} — see 6a22394")
  end
  masked.to_enum(:scan, /\{\{.*?(?:\}\}|$)/).each do
    m = Regexp.last_match
    next if m[0].match?(/\A#{LIQUID_ASSET}\z/o)

    error(at[m.begin(0)], "`#{m[0][0, 40]}` is evaluated by Liquid, not shown; wrap it in {% raw %}…{% endraw %} — see 6a22394")
  end
  if (i = masked.index("Traceback (most recent call last)"))
    error(at[i], "leftover Python traceback from a notebook run — see 6a22394")
  end

  page_url = fm["permalink"].to_s
  refs = masked.to_enum(:scan, /!\[[^\]]*\]\(\s*(\{\{.*?\}\}|<[^>]+>|[^)\s]+)/).map { Regexp.last_match }
  refs += masked.to_enum(:scan, /<img\b[^>]*?\ssrc\s*=\s*["']([^"']+)["']/i).map { Regexp.last_match }
  refs.each do |m|
    src = m[1].delete_prefix("<").delete_suffix(">")
    url = resolve_asset(page_url, src) or next
    next if served_file?(url)

    error(at[m.begin(0)], "image `#{src}` resolves to #{url} on #{page_url}, which does not exist")
  end
end

# ----------------------------------------------------------------- repo-wide

tracked = `git ls-files -z --cached --others --exclude-standard 2>#{File::NULL}`.split("\0")
tracked = Dir.glob("**/*", File::FNM_DOTMATCH).reject { |p| p.start_with?(".git/", "_site/", "vendor/", "node_modules/") } if tracked.empty?
tracked.each do |path|
  next unless path.match?(/\.(md|markdown|html|liquid|ya?ml|scss|css|js|rb|py|txt|bib|json)\z/) && text_file?(path)

  text = read(path)
  if (i = text =~ /^(?:<{7}|>{7})(?: |$)/)
    error("#{path}:#{line_of(text, i)}", "unresolved merge conflict marker — see DEPLOYMENT_GUIDE problem 1")
  end
end

Dir.glob("_sass/**/*.scss").each do |path|
  text = read(path)
  if (i = text.index("color.channel("))
    error("#{path}:#{line_of(text, i)}", "color.channel() breaks the CI sass-embedded build; use red()/green()/blue() — see DEPLOYMENT_GUIDE problem 3")
  end
end

css_ms = read("_sass/_base.scss")[/html\.transition\b[^{]*\{[^}]*?transition:\s*all\s+(\d+)ms/m, 1]
js_ms = read("assets/js/theme.js")[/let transTheme\b.*?classList\.remove\("transition"\);?\s*\},\s*(\d+)\s*\)/m, 1]
if css_ms.nil? || js_ms.nil?
  error("assets/js/theme.js", "cannot find the theme transition timings (html.transition in _sass/_base.scss, transTheme in theme.js); update this check")
elsif css_ms != js_ms
  error("assets/js/theme.js", "transTheme removes .transition after #{js_ms}ms but the CSS transition lasts #{css_ms}ms, so theme switches flash — see 58b968f")
end

# Literal colors in the notes layout stay light in dark mode. Use theme
# variables; var(--x, #fff) fallbacks are fine.
layout = read("_layouts/note_with_toc.html")
layout.each_line.with_index(1) do |line, n|
  next if line.include?("check-site: allow-color")

  if (m = line.gsub(/var\([^()]*\)/, "").match(/#\h{3,8}\b|rgba?\(/))
    error("_layouts/note_with_toc.html:#{n}", "hard-coded color `#{m[0]}` ignores dark mode; use var(--global-...) — see 0e34bc4")
  end
end

# Media nothing links to is dead weight in every deploy. Warn, don't fail.
corpus = REFERENCE_SOURCES.flat_map { |s| File.directory?(s) ? Dir.glob("#{s}/**/*") : [s] }
                          .select { |p| text_file?(p) }
                          .map { |p| percent_decode(read(p)) }.join("\n")
MEDIA_DIRS.flat_map { |d| Dir.glob("#{d}/**/*") }.select { |p| File.file?(p) }.sort.each do |path|
  warn_(path, "not referenced anywhere; delete it or link it") unless corpus.include?(path.delete_prefix("assets/"))
end

# -------------------------------------------------------------------- report

@warnings.each { |w| puts "warning  #{w}" }
@errors.each { |e| puts "ERROR    #{e}" }
puts "#{docs.size} documents checked: #{@errors.size} error(s), #{@warnings.size} warning(s)"
exit(@errors.empty? ? 0 : 1)
