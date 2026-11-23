#-*-coding:GBK -*-
from __future__ import annotations

import argparse
import pathlib
import gradio as gr
import numpy as np

HW2_SELECTION_JS = r"""
// Keep selection feedback local: no image serialization or server round trip.
element.addEventListener("click", (event) => {
    const thumbnail = event.target.closest("button.thumbnail-item");
    if (!thumbnail || !element.contains(thumbnail)) return;

    // Svelte owns the Gallery's class list, so keep our state in a data attribute.
    const selected = thumbnail.getAttribute("data-hw2-selected") !== "true";
    thumbnail.setAttribute("data-hw2-selected", String(selected));
    thumbnail.setAttribute("aria-pressed", String(selected));
});

// Python changes this value only when a completely new candidate pool is ready.
watch("value", () => {
    element.querySelectorAll('[data-hw2-selected="true"]').forEach((thumbnail) => {
        thumbnail.setAttribute("data-hw2-selected", "false");
        thumbnail.setAttribute("aria-pressed", "false");
    });
});
"""

def create_demo_hw1(process):
    with gr.Blocks() as demo:
        gr.Markdown("## 作业一: 图像色相/饱和度/亮度/对比度调整工具")
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    sources=['upload', 'webcam', 'clipboard'],
                    type='numpy', image_mode='RGB', label='输入图像'
                )
                mode = gr.Radio(
                    ["色相/饱和度", "亮度/对比度"],
                    label="模式", value="色相/饱和度"
                )
                h_slider = gr.Slider(minimum=-180, maximum=180, label="色相（单位：°）", value=0, step=1.0)
                s_slider = gr.Slider(minimum=-1, maximum=1, label="自然饱和度", value=0, step=0.01)
                l_slider = gr.Slider(minimum=-1, maximum=1, label="明度", value=0, step=0.01)
                brightness = gr.Slider(minimum=-1, maximum=1, label="亮度", value=0, step=0.01, visible=False)
                contrast = gr.Slider(minimum=-1, maximum=1, label="对比度", value=0, step=0.01, visible=False)
            with gr.Column(scale=3):
                gr.Markdown("每行左侧为 OpenCV，中间为手写实现，最右边是差异图")
                opencv_outputs = []
                manual_outputs = []
                difference_outputs = []
                for label in ["输出图像", "R通道", "G通道", "B通道", "H通道", "S通道", "L通道"]:
                    with gr.Row():
                        opencv_outputs.append(gr.Image(
                            type='numpy', format='png', label=f'{label} - OpenCV',
                            interactive=False, height=280
                        ))
                        manual_outputs.append(gr.Image(
                            type='numpy', format='png', label=f'{label} - 手写',
                            interactive=False, height=280
                        ))
                        difference_outputs.append(gr.Image(
                            type='numpy', format='png', label=f'{label} - 绝对差',
                            interactive=False, height=280
                        ))

        inputs = [input_image, mode, h_slider, s_slider, l_slider, brightness, contrast]
        outputs = opencv_outputs + manual_outputs + difference_outputs

        def process_comparison(image, *settings):
            if image is None:
                return [None] * len(outputs)
            results = process(image, *settings)
            differences = [
                np.abs(left.astype(np.int16) - right.astype(np.int16)).astype(np.uint8)
                for left, right in zip(results[:7], results[7:])
            ]
            return results + differences

        input_image.change(fn=process_comparison, inputs=inputs, outputs=outputs)

        def update_mode(mode):
            show_hls = mode == "色相/饱和度"
            return (
                gr.update(visible=show_hls), gr.update(visible=show_hls),
                gr.update(visible=show_hls), gr.update(visible=not show_hls),
                gr.update(visible=not show_hls)
            )

        mode.change(
            update_mode, inputs=[mode],
            outputs=[h_slider, s_slider, l_slider, brightness, contrast]
        ).then(fn=process_comparison, inputs=inputs, outputs=outputs)

        for slider in [h_slider, s_slider, l_slider, brightness, contrast]:
            slider.release(fn=process_comparison, inputs=inputs, outputs=outputs)

    return demo

def create_demo_hw2(process, generate_candidates, build_edit_vector, edit_image):
    def selection_summary(current):
        total = len(current["candidate_images"])
        selected = len(current["selected_indices"])
        return f"已选择 {selected} 张正样本，未选择的 {total - selected} 张作为负样本"

    def vector_status_text(current):
        if current["edit_vector"] is None:
            return "现在还没有编辑向量！先去生成一个吧！"
        return f"现在的编辑向量对应的性质是：{current['attribute']}！"

    def generate_original(seed_value, current):
        image = process(seed_value)
        updated = dict(current, original_seed=int(seed_value))
        return (
            image, None, updated, gr.update(interactive=updated["edit_vector"] is not None),
            vector_status_text(updated),
        )

    def generate_candidate_grid(num_image, current):
        if num_image is None:
            raise gr.Error("请输入图片数量！")
        images, latents = generate_candidates(num_image)
        updated = dict(
            current, candidate_images=list(images),
            candidate_latents=latents, selected_indices=[], edit_vector=None, attribute="",
            pool_revision=current["pool_revision"] + 1,
        )
        return (
            gr.update(value=[(image, f"{index + 1:02d}") for index, image in enumerate(images)], rows=(num_image + 7) // 8),
            updated, gr.update(visible=True), "",
            selection_summary(updated), vector_status_text(updated) + "请先补充性质并完成选图！",
            gr.update(interactive=False), None, updated["pool_revision"],
        )

    def toggle_candidate(current, pool_revision, event: gr.SelectData):
        if pool_revision != current["pool_revision"]:
            return current, selection_summary(current), gr.skip(), gr.skip(), gr.skip()
        index = event.index
        if not isinstance(index, int) or not 0 <= index < len(current["candidate_images"]):
            raise gr.Error("请先生成候选图片，再点击图片进行选择！\n你是怎么触发这个警告的…？我本来都打算删掉的")
        selected = set(current["selected_indices"])
        if index in selected:
            selected.remove(index)
        else:
            selected.add(index)
        updated = dict(current, selected_indices=sorted(selected), edit_vector=None, attribute="")
        return (
            updated, selection_summary(updated), vector_status_text(updated) + "选择已更改，请重新确认~",
            gr.update(interactive=False), None,
        )

    def invalidate_edit_vector(current):
        updated = dict(current, edit_vector=None, attribute="")
        return updated, vector_status_text(updated) + "性质已更改，请重新确认~", gr.update(interactive=False), None

    def confirm_edit_vector(attribute_value, current):
        attribute_value = (attribute_value or "").strip()
        if not attribute_value:
            raise gr.Error("请先填写一个性质~例如：微笑、男、长发……")
        total = len(current["candidate_images"])
        selected = current["selected_indices"]
        if total == 0:
            raise gr.Error("请先随机生成候选图片！")
        if not selected or len(selected) == total:
            raise gr.Error("至少选择一张图片，并至少保留一张未选择的图片~")
        vector = build_edit_vector(current["candidate_latents"], list(selected))
        if vector is None:
            raise gr.Error("编辑向量函数出问题了！可是在本地是没有问题的…")
        updated = dict(current, edit_vector=vector, attribute=attribute_value)
        ready = updated["original_seed"] is not None
        message = vector_status_text(updated)
        if not ready:
            message += "请先在上方生成原图，再进行编辑~"
        gr.Success("编辑向量已生成！", duration=3, title="生成成功")
        return updated, message, gr.update(interactive=ready), None

    def edit_original(current):
        if current["original_seed"] is None:
            raise gr.Error("请先在上方生成一张原图~")
        if current["edit_vector"] is None:
            raise gr.Error("还没有生成编辑向量哦！请先完成下方的选图步骤")
        image = edit_image(current["original_seed"], current["edit_vector"])
        if image is None:
            raise gr.Error("编辑函数出问题了！可是在本地是没有问题的…")
        return image

    with gr.Blocks() as demo:
        session = gr.State({
            "original_seed": None, "candidate_images": [],
            "candidate_latents": None, "selected_indices": [],
            "edit_vector": None, "attribute": "", "pool_revision": 0,
        })
        gr.Markdown("## 作业二: 基于GAN的图像生成编辑工具")
        with gr.Row():
            with gr.Column(scale=1):
                seed = gr.Number(
                    value=0, precision=0, minimum=0, maximum=2**32 - 1, label="随机种子",
                )
                with gr.Row():
                    run_button = gr.Button("生成", variant="primary")
                    edit_button = gr.Button("编辑", interactive=False)
                vector_status = gr.Markdown(vector_status_text(session.value))
            with gr.Column(scale=3):
                with gr.Row():
                    output_image = gr.Image(type="numpy", format="png", label="生成的图像", interactive=False)
                    edited_image = gr.Image(type="numpy", format="png", label="编辑后图像", interactive=False)

        gr.Markdown("---\n### 图像编辑功能")
        with gr.Row():
            num_image = gr.Number(
                value=64, precision=0, minimum=2, maximum=1024, step=1, label="图片数量", scale=1,
            )
            candidate_button = gr.Button("随机生成图片", scale=3)
        with gr.Group(visible=False) as selection_panel:
            attribute = gr.Textbox(label="性质", placeholder="例如：微笑、男、长发……")
            gr.Markdown("点击选择所有满足该性质的图片，再点一次可取消。未选中的图片将作为负样本")
            with gr.HTML(
                value=0, html_template="@children",
                js_on_load=HW2_SELECTION_JS,
                css_template="""
                    .thumbnail-item { position: relative; }
                    .thumbnail-item.selected {
                        box-shadow: none !important;
                        border-color: transparent !important;
                    }
                    .thumbnail-item[data-hw2-selected="true"] {
                        outline: 3px solid #14b450 !important;
                        outline-offset: -3px;
                    }
                    .thumbnail-item[data-hw2-selected="true"]::after {
                        content: "已选";
                        position: absolute; top: 2px; right: 2px;
                        background: #148d46; color: white;
                        padding: 2px 4px; border-radius: 4px;
                        font-size: 12px; pointer-events: none;
                    }
                """,
            ) as selection_display:
                gallery = gr.Gallery(
                    label="候选图片", columns=8, rows=1, height="auto",
                    object_fit="contain", allow_preview=False, interactive=False,
                    format="png", buttons=[],
                )
            selection_info = gr.Markdown("尚未选择图片")
            confirm_button = gr.Button("选择完毕！生成编辑向量", variant="primary")

        queue_options = dict(concurrency_id="hw2", concurrency_limit=1)
        run_button.click(
            fn=generate_original, inputs=[seed, session],
            outputs=[output_image, edited_image, session, edit_button, vector_status], **queue_options,
        )
        candidate_button.click(
            fn=generate_candidate_grid, inputs=[num_image, session],
            outputs=[gallery, session, selection_panel, attribute, selection_info,
                     vector_status, edit_button, edited_image, selection_display], **queue_options,
        )
        gallery.select(
            fn=toggle_candidate, inputs=[session, selection_display],
            outputs=[session, selection_info, vector_status, edit_button, edited_image],
            trigger_mode="multiple", show_progress="hidden", **queue_options,
        )
        attribute.input(
            fn=invalidate_edit_vector, inputs=[session],
            outputs=[session, vector_status, edit_button, edited_image], **queue_options,
        )
        confirm_button.click(
            fn=confirm_edit_vector, inputs=[attribute, session],
            outputs=[session, vector_status, edit_button, edited_image], **queue_options,
        )
        edit_button.click(
            fn=edit_original, inputs=[session], outputs=[edited_image], **queue_options,
        )
    return demo

def create_demo_hw3(function_hw3_cugan_2, function_hw3_edsr_2, function_hw3_cugan_3, function_hw3_edsr_3, function_hw3_noise):
    with gr.Blocks() as demo:
        gr.Markdown("## 作业三: 漫画图像超分辨率工具")
        with gr.Row():
            with gr.Column(scale=3):
                input_image = gr.Image(
                    sources=['upload', 'webcam', 'clipboard'],
                    type='numpy', image_mode='RGB', label='输入漫画图像'
                )
            with gr.Column(scale=1):
                run_btn_cugan_2 = gr.Button('生成 Real-CUGAN 两倍放大图像')
                run_btn_edsr_2 = gr.Button('生成 EDSR 两倍放大图像')
                run_btn_cugan_3 = gr.Button('生成 Real-CUGAN 三倍放大图像')
                run_btn_edsr_3 = gr.Button('生成 EDSR 三倍放大图像')
                run_btn_noise = gr.Button('图像降质')

        with gr.Row():
            output_image_1 = gr.Image(type='numpy', label='Real-CUGAN 两倍放大图像', interactive=False)
            output_image_2 = gr.Image(type='numpy', label='EDSR 两倍放大图像', interactive=False)

        with gr.Row():
            output_image_3 = gr.Image(type='numpy', label='Real-CUGAN 三倍放大图像', interactive=False)
            output_image_4 = gr.Image(type='numpy', label='EDSR 三倍放大图像', interactive=False)

        with gr.Row():
            output_image_5 = gr.Image(type='numpy', label='高斯噪声', interactive=False)
            output_image_6 = gr.Image(type='numpy', label='椒盐噪声', interactive=False)
            output_image_7 = gr.Image(type='numpy', label='JPEG 压缩', interactive=False)

        run_btn_cugan_2.click(fn=function_hw3_cugan_2, inputs=[input_image], outputs=output_image_1)
        run_btn_edsr_2.click(fn=function_hw3_edsr_2, inputs=[input_image], outputs=output_image_2)
        run_btn_cugan_3.click(fn=function_hw3_cugan_3, inputs=[input_image], outputs=output_image_3)
        run_btn_edsr_3.click(fn=function_hw3_edsr_3, inputs=[input_image], outputs=output_image_4)
        run_btn_noise.click(fn=function_hw3_noise, inputs=[input_image], outputs=[output_image_5, output_image_6, output_image_7])

    return demo

def create_demo_hw4(process, gaussian_noise, salt_pepper_noise, uniform_noise, jpeg_compression):
    with gr.Blocks() as demo:
        gr.Markdown("## 作业四: 图像去噪工具")
        with gr.Row():
            with gr.Column(scale=3):
                input_image = gr.Image(
                    sources=['upload', 'webcam', 'clipboard'],
                    type="numpy", image_mode="RGB", label="输入带噪图像",
                )
            with gr.Column(scale=1, min_width=120):
                run_button = gr.Button("去噪", variant="primary")
            with gr.Column(scale=3):
                output_image = gr.Image(
                    type="numpy", format="png", label="去噪结果", interactive=False,
                )

        gr.Markdown("---\n### 加噪图片工坊")
        with gr.Row():
            workshop_image = gr.Image(
                sources=['upload', 'webcam', 'clipboard'],
                type="numpy", image_mode="RGB", label="输入图像",
            )

        with gr.Row():
            with gr.Column(scale=1):
                gaussian_button = gr.Button("生成高斯噪声图像")
                gaussian_variance = gr.Slider(
                    minimum=0, maximum=2500, step=1, value=625,
                    label="高斯噪声方差",
                    info="设为 0 时，会在 1-2500 内随机选择方差",
                )
            with gr.Column(scale=3):
                gaussian_output = gr.Image(
                    type="numpy", format="png", label="高斯噪声图像",
                    interactive=False, height=300,
                )

        with gr.Row():
            with gr.Column(scale=1):
                salt_pepper_button = gr.Button("生成椒盐噪声图像")
                salt_pepper_probability = gr.Slider(
                    minimum=0, maximum=1, step=0.002, value=0.05,
                    label="椒盐噪声阈值",
                    info="产生噪声的概率（RGB 三通道独立加噪）",
                )
            with gr.Column(scale=3):
                salt_pepper_output = gr.Image(
                    type="numpy", format="png", label="椒盐噪声图像",
                    interactive=False, height=300,
                )

        with gr.Row():
            with gr.Column(scale=1):
                uniform_button = gr.Button("生成均匀噪声图像")
                uniform_amplitude = gr.Slider(
                    minimum=0, maximum=50, step=1, value=25,
                    label="均匀噪声幅度 a",
                )
            with gr.Column(scale=3):
                uniform_output = gr.Image(
                    type="numpy", format="png", label="均匀噪声图像",
                    interactive=False, height=300,
                )

        with gr.Row():
            with gr.Column(scale=1):
                jpeg_button = gr.Button("生成 JPEG 压缩图像")
                jpeg_quality = gr.Slider(
                    minimum=1, maximum=100, step=1, value=70,
                    label="JPEG 质量",
                    info="数值越大，图像质量越高，压缩损失越小",
                )
            with gr.Column(scale=3):
                jpeg_output = gr.Image(
                    type="numpy", format="png", label="JPEG 压缩图像",
                    interactive=False, height=300,
                )

        run_button.click(fn=process, inputs=[input_image], outputs=[output_image])
        gaussian_button.click(
            fn=gaussian_noise, inputs=[workshop_image, gaussian_variance],
            outputs=[gaussian_output],
        )
        salt_pepper_button.click(
            fn=salt_pepper_noise, inputs=[workshop_image, salt_pepper_probability],
            outputs=[salt_pepper_output],
        )
        uniform_button.click(
            fn=uniform_noise, inputs=[workshop_image, uniform_amplitude],
            outputs=[uniform_output],
        )
        jpeg_button.click(
            fn=jpeg_compression, inputs=[workshop_image, jpeg_quality],
            outputs=[jpeg_output],
        )
    return demo

def create_demo_hw5(process):
    with gr.Blocks() as demo:
        gr.Markdown('## 作业五: 图像提亮工具') 
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(sources=['upload', 'webcam', 'clipboard'], type='numpy', label='输入图像')
                run_button = gr.Button(value='运行')
            with gr.Column():
                output_image_base = gr.Image(type='numpy', label='BasicAE 输出图像', interactive=False)
            with gr.Column():
                output_image_zero = gr.Image(type='numpy', label='Zero_DCE 输出图像', interactive=False)

        run_button.click(fn=process,
                        inputs=[input_image],
                        outputs=[output_image_base, output_image_zero])
    return demo