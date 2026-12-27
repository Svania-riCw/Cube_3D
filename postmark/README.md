# 寄往第六面 · Six Postmarks

打开 [单文件原型](../demo/Six_Postmarks.html)。支持 WebGL 2 的浏览器可直接运行，建筑模型、地图、文字都已内嵌。仅主动点击来源链接会打开外部网站。地图拖动平移，滚轮或加减按钮缩放。重合点会列出附近建筑。任选六处，点击「装入魔方」。点选站名转向对应面，可改写六段文字并导出 PNG。关闭网页会丢弃改写内容，先保存信笺即可留存。

## 一次演示

1. 先问观众，如果十年后你只能用六个地方认出今天的自己，会是哪六处？
2. 点击「示例来信」。从曾经的[新加坡邮政总局](https://www.fullertonhotels.com/the-fullerton-heritage-singapore/properties/the-fullerton-hotel-singapore)出发，在河面看见倒影，在穹顶下想起童年，在天文台望见星空。到第五站，叙述者低头查地图，差点错过头顶的门楼。第六站，雪花落在鼻尖上。
3. 点击「打乱魔方」，让观众找六个中心字。每一对相反的面分别写着启程与归家、跨越与回首、相遇与仰望。六站按 D、F、R、L、B、U 顺序装配。外层转动时，中心可以旋转，仍然留在各自的面。
4. 点击「逐层复原」。邮戳拼好后，有实景模型的面会升起建筑。停几秒，让观众读出回信。点「保存六站信笺」带走这段旅程。六字回信固定，六段正文可以自由改写。

## 实现范围与来源

- 100 个可选点位包括单体建筑、建筑群和遗址。前 6 个来自 [FUNES.WORLD](https://funes.world/datasets/open-3d-architecture) 的场景页面和本项目的实拍重建，采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。网格制作方式与局限见[世界遗迹说明](../demo/Heritage_README.md)。另外 94 处来自 [UNESCO Datahub 的 World Heritage List](https://data.unesco.org/explore/assets/whc001/)，使用入选地点或组成部分的代表坐标，显示名称为中文简称。建筑群的标记用于导航，不代表单体精确轮廓。底图使用 [Natural Earth 1:110m 陆地轮廓](https://www.naturalearthdata.com/about/terms-of-use/)，省略南极。各站提供来源链接，信中情节均为创作。
- 94 处候选目前以地理邮戳表示。示例行程的实景与原先盲拼试验的六面顺序相同。所有行程复用同一条已经验证的打乱与复原动作。运行时会核对 27 个块归位和朝向。自选组合、邮戳图片没有重新交给 DINOv2 做识别。若要对任意六站做视觉盲拼，需准备每处的正射图与九块网格，再对当次打乱得到的 54 个图块运行求解器。
- 运行时仅读取已整理好的 sites.json、land.json、旧版 trials.json 和六个 GLB。Node 环境安装 esbuild 和 Playwright 后，从仓库根目录执行 `node postmark/build.mjs` 和 `node postmark/check.mjs`。测试使用 CUBE_CHROME 指定的 Chromium，默认位置为 .cube-local/browser/chromium。Three.js 的 MIT 许可保留在 HTML 中。
