import os

import gradio as gr

from add_cv import add_cv

from search import search
from main import generate_answer



def upload_cv(file):

    return add_cv(file)



def ask(question):

    results = search(
        question,
        k=5
    )

    return generate_answer(
        question,
        results
    )



with gr.Blocks() as demo:


    gr.Markdown(
        "# AI CV Recruitment Assistant"
    )


    with gr.Tab("Add CV"):


        pdf = gr.File(
            label="Upload CV PDF",
            file_types=[".pdf"],
            type="filepath"
        )


        upload_btn = gr.Button(
            "Store CV"
        )


        upload_result = gr.Textbox()


        upload_btn.click(

            upload_cv,

            inputs=pdf,

            outputs=upload_result

        )



    with gr.Tab("Search Candidates"):


        question = gr.Textbox(
            label="Ask about candidates"
        )


        ask_btn = gr.Button(
            "Search"
        )


        answer = gr.Textbox(
            lines=10
        )


        ask_btn.click(

            ask,

            inputs=question,

            outputs=answer

        )



if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860"))
    )