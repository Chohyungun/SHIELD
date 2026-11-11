// NOVA508 현장 서버 화면 — 목록 자동 갱신 · 검토 시간 기록 · 저장 중 버튼 잠금. 외부 호출 없음.
(function () {
  "use strict";

  // 목록 자동 갱신: 실패해도 기존 표는 그대로 두고 상태 줄만 바꾼다.
  var box = document.querySelector("[data-refresh-seconds]");
  if (box) {
    var seconds = parseInt(box.getAttribute("data-refresh-seconds"), 10) || 0;
    var status = document.getElementById("refresh-status");
    var busy = false;
    var refresh = function () {
      var current = document.getElementById("events-table");
      if (busy || !current) { return; }
      busy = true;
      status.setAttribute("data-refresh-state", "loading");
      status.textContent = "갱신 중…";
      fetch("/fragments/events-table" + window.location.search, { headers: { "Accept": "text/html" } })
        .then(function (r) {
          if (!r.ok) { throw new Error(String(r.status)); }
          return r.text();
        })
        .then(function (html) {
          var holder = document.createElement("div");
          holder.innerHTML = html; // 서버가 이스케이프해 렌더링한 조각
          var fresh = holder.querySelector("#events-table");
          if (fresh) {
            current.replaceWith(fresh);
            // 빈 목록 → 이벤트 도착처럼 상태가 바뀌면 main 의 data-state 도 따라 바꾼다
            var main = document.getElementById("main");
            var listState = fresh.getAttribute("data-list-state");
            if (main && listState) { main.setAttribute("data-state", listState); }
          }
          status.setAttribute("data-refresh-state", "idle");
          status.textContent = "마지막 갱신 " + new Date().toLocaleTimeString("ko-KR");
        })
        .catch(function () {
          status.setAttribute("data-refresh-state", "error");
          status.textContent = "갱신 실패 · '지금 갱신' 으로 재시도";
        })
        .finally(function () { busy = false; });
    };
    var now = document.getElementById("refresh-now");
    if (now) { now.addEventListener("click", refresh); }
    if (seconds > 0) { window.setInterval(refresh, seconds * 1000); }
  }

  document.querySelectorAll('[data-report-print]').forEach(function (button) {
    button.addEventListener('click', function () { window.print(); });
  });
  document.querySelectorAll('[data-evidence-viewer]').forEach(function (viewer) {
    var views = viewer.querySelectorAll('[data-image-view]');
    var message = viewer.querySelector('[data-viewer-status]');
    var imageState = viewer.querySelector('[data-image-state]').getAttribute('data-image-state');
    var image = viewer.querySelector('svg.overlay');
    var fullView = image ? image.getAttribute('viewBox') : null;
    function setImageFrame(frame) {
      if (!image) { return; }
      image.setAttribute('viewBox', frame);
      var dimensions = frame.split(/\s+/).map(Number);
      var fontSize = Math.max(dimensions[2] / Math.max(image.clientWidth, 1),
        dimensions[3] / Math.max(image.clientHeight, 1)) * 12;
      image.querySelectorAll('.bbox-label').forEach(function (label) {
        label.setAttribute('font-size', String(fontSize));
        var box = image.querySelector('rect[data-bbox-index="' + label.getAttribute('data-bbox-index') + '"]');
        label.setAttribute('x', String(Number(box.getAttribute('x')) + fontSize * 0.25));
        label.setAttribute('y', String(Number(box.getAttribute('y')) + fontSize));
      });
    }
    if (image) { setImageFrame(fullView); }
    window.addEventListener('resize', function () { if (image) { setImageFrame(image.getAttribute('viewBox')); } });
    var reset = viewer.querySelector('[data-reset-image]');
    function resetImage() {
      if (image) { setImageFrame(fullView); }
      viewer.setAttribute('data-has-selection', 'false');
      viewer.querySelectorAll('[data-detection-index]').forEach(function (item) { item.setAttribute('aria-pressed', 'false'); });
      viewer.querySelectorAll('.is-selected').forEach(function (item) { item.classList.remove('is-selected'); });
    }
    function setView(view) {
      viewer.setAttribute('data-view', view);
      views.forEach(function (button) {
        button.setAttribute('aria-pressed', String(button.getAttribute('data-image-view') === view));
      });
      viewer.querySelector('[data-image-panel]').hidden = view === 'gradcam';
      viewer.querySelector('[data-gradcam-panel]').hidden = view !== 'gradcam';
      message.textContent = view === 'gradcam' ? 'Grad-CAM 미연동 · 설명 맵 없음' :
        imageState === 'not-sent' ? '원본 이미지 미전송 · 위치 좌표만 확인 가능' :
        view === 'original' ? '원본 표시 · 검출 상자 숨김' :
        imageState === 'pending' ? '이미지 수신 대기' :
        imageState === 'roi' ? '검출 영역(ROI) 표시' : '검출 상자 표시 중';
    }
    views.forEach(function (button) {
      button.addEventListener('click', function () {
        var view = button.getAttribute('data-image-view');
        if (view === 'original') { resetImage(); }
        setView(view);
      });
    });
    if (reset) { reset.addEventListener('click', function () { resetImage(); setView('boxes'); }); }
    var choices = viewer.querySelectorAll('[data-detection-index]');
    choices.forEach(function (button) {
      button.addEventListener('click', function () {
        var wasSelected = button.getAttribute('aria-pressed') === 'true';
        var index = button.getAttribute('data-detection-index');
        setView('boxes');
        viewer.setAttribute('data-has-selection', String(!wasSelected));
        choices.forEach(function (choice) { choice.setAttribute('aria-pressed', String(!wasSelected && choice === button)); });
        viewer.querySelectorAll('[data-bbox-index], [data-roi-index]').forEach(function (box) {
          box.classList.toggle('is-selected', !wasSelected &&
            (box.getAttribute('data-bbox-index') === index || box.getAttribute('data-roi-index') === index));
        });
        if (image) {
          var selectedBox = viewer.querySelector('rect.bbox.is-selected');
          if (selectedBox) {
            var dimensions = fullView.split(/\s+/).map(Number);
            var x = Number(selectedBox.getAttribute('x')), y = Number(selectedBox.getAttribute('y'));
            var width = Number(selectedBox.getAttribute('width')), height = Number(selectedBox.getAttribute('height'));
            var padding = Math.max(width, height) * 0.5;
            var left = Math.max(0, x - padding), top = Math.max(0, y - padding);
            setImageFrame([left, top, Math.min(dimensions[2] - left, width + padding * 2),
              Math.min(dimensions[3] - top, height + padding * 2)].join(' '));
          } else { setImageFrame(fullView); }
        }
        if (!wasSelected) {
          message.textContent = '검출' + ' #' + index + ' 선택 · ' +
            (imageState === 'not-sent' ? '원본 미전송 · 좌표 확인' : imageState === 'pending' ? '이미지 수신 대기' :
             imageState === 'roi' ? '해당 ROI 강조' : '선택 영역 확대 · 전체 보기로 복귀');
        }
      });
    });
  });
  // 작성 중인 내용을 잃지 않도록 이동 전에 브라우저의 기본 확인을 사용한다.
  function preserveForm(form) {
    var dirty = form.getAttribute('data-preserved') === 'true';
    var submitted = false;
    form.addEventListener('input', function () { dirty = true; });
    form.addEventListener('submit', function () { submitted = true; });
    window.addEventListener('beforeunload', function (event) {
      if (dirty && !submitted) { event.preventDefault(); event.returnValue = ''; }
    });
  }
  document.querySelectorAll('[data-preserve-form]').forEach(preserveForm);
  // 문서 편집: 읽는 모양으로 수정하고 저장 시 Markdown으로 직렬화한다.
  function documentMarkdown(node) {
    if (node.nodeType === 3) { return node.nodeValue; }
    if (node.nodeType !== 1) { return ""; }
    var tag = node.tagName;
    if (tag === "BR") { return "\n"; }
    if (tag === "TABLE") {
      var rows = Array.from(node.querySelectorAll("tr")).map(function (row) {
        return Array.from(row.cells).map(function (cell) {
          return cell.textContent.trim().replace(/\n/g, " ").replace(/\|/g, "\\|");
        });
      });
      if (!rows.length) { return ""; }
      var table = ["| " + rows[0].join(" | ") + " |",
        "|" + rows[0].map(function () { return "---"; }).join("|") + "|"];
      rows.slice(1).forEach(function (row) { table.push("| " + row.join(" | ") + " |"); });
      return table.join("\n") + "\n\n";
    }
    if (tag === "UL" || tag === "OL") {
      return Array.from(node.children).map(function (item) {
        return "- " + item.textContent.trim();
      }).join("\n") + "\n\n";
    }
    var value = Array.from(node.childNodes).map(documentMarkdown).join("");
    return value + ((tag === "P" || tag === "DIV") ? "\n\n" : "");
  }
  document.querySelectorAll("form[data-rich-report-form]").forEach(function (form) {
    preserveForm(form);
    var editors = form.querySelectorAll("[data-rich-section]");
    editors.forEach(function (editor) {
      editor.hidden = false;
      editor.reportOriginalMarkup = editor.innerHTML;
      editor.addEventListener("input", function () {
        var count = 0;
        editors.forEach(function (item) {
          var changed = item.innerHTML !== item.reportOriginalMarkup;
          var mark = form.querySelector('[data-section-state="' + item.getAttribute('data-rich-section') + '"]');
          if (mark) { mark.textContent = changed ? '수정됨' : ''; }
          if (changed) { count += 1; }
        });
        var status = form.querySelector("[data-edit-status]");
        if (status) { status.textContent = count ? count + '개 항목 수정 · 저장 전' : '수정한 항목 없음'; }
      });
      editor.addEventListener("paste", function (event) {
        event.preventDefault();
        var selection = window.getSelection();
        if (!selection || !selection.rangeCount) { return; }
        var range = selection.getRangeAt(0);
        range.deleteContents();
        var text = document.createTextNode(event.clipboardData.getData("text/plain"));
        range.insertNode(text);
        range.setStartAfter(text);
        range.collapse(true);
        selection.removeAllRanges();
        selection.addRange(range);
        editor.dispatchEvent(new Event("input", { bubbles: true }));
      });
    });
    document.body.classList.add("rich-edit-ready");
    form.addEventListener("submit", function () {
      editors.forEach(function (editor) {
        if (editor.innerHTML === editor.reportOriginalMarkup) { return; }
        var field = form.querySelector("textarea[name=section_" + editor.getAttribute("data-rich-section") + "]");
        var value = Array.from(editor.childNodes).map(documentMarkdown).join("");
        field.value = value.replace(/\n{3,}/g, "\n\n").trim() + "\n";
      });
    });
  });

  // 검토 시간(화면을 연 때부터 제출까지, ms) — E06 의 사람 검토 시간 원자료(선택).
  var opened = window.performance ? performance.now() : Date.now();
  document.querySelectorAll("form[data-review-form]").forEach(function (form) {
    form.addEventListener("submit", function () {
      var field = form.querySelector("input[name=review_duration_ms]");
      if (field) {
        var t = window.performance ? performance.now() : Date.now();
        field.value = String(Math.round(t - opened));
      }
      // 제출이 시작된 뒤 잠근다(먼저 잠그면 버튼 값이 빠진다).
      window.setTimeout(function () {
        form.querySelectorAll("button").forEach(function (b) { b.disabled = true; });
      }, 0);
    });
  });
})();
