from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda, RunnableParallel
import matplotlib.pyplot as plt
import io
import PIL.Image as PILImage
import base64
import dotenv
dotenv.load_dotenv()


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
prompt_template = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            "Your task is generate 4 prompts, which will be given to gemini 2.0 flash preview image generation according to the requirement of the user"
        ),
        SystemMessage(
            'The four prompts should be given in the format ["prompt1", "prompt2", "prompt3"], don\'t use any codeblocks, and if you want to use quotes inside, only use single quotes'
        ),
        HumanMessage(
            "the logo of a machine learning club named Scale, the image will be judged on clarity, relavance, creativity, simplicity"
        ),
    ]
)
# response = model.invoke(messages)


# prompt_list = (eval(response.content))

image_model = ChatGoogleGenerativeAI(
    model="models/gemini-2.0-flash-preview-image-generation"
).with_config(dict(response_modalities=["TEXT", "IMAGE"]))


image_chain = (
    ChatPromptTemplate.from_messages(
        {
            "role": "user",
            "content": "{prompt}",
        }
    )
    | image_model
)




def process_images(images):

    for i in range(4):
        show_image(images[str(i+1)],i)


def show_image(response, i):
    def _get_image_base64(response: AIMessage) -> None:
        image_block = next(
            block
            for block in response.content
            if isinstance(block, dict) and block.get("image_url")
        )
        return image_block["image_url"].get("url").split(",")[-1]

    image_base64 = _get_image_base64(response)
    img = PILImage.open(io.BytesIO(base64.b64decode(image_base64)))

    plt.imshow(img)
    plt.axis("off")  
    plt.savefig(f"{i}.png")
    plt.show()



def eval_and_return(x):
    return eval(x)


def generate_image(prompts):
    return image_model.invoke(
        [{"role": "user", "content": prompts[0]}],
        generation_config=dict(response_modalities=["TEXT", "IMAGE"]),
    )

def invoke_judge():
    image_file_path = "0.png"

    with open(image_file_path, "rb") as image_file:
        encoded_image1 = base64.b64encode(image_file.read()).decode("utf-8")
    image_file_path = "1.png"

    with open(image_file_path, "rb") as image_file:
        encoded_image2 = base64.b64encode(image_file.read()).decode("utf-8")
    image_file_path = "2.png"

    with open(image_file_path, "rb") as image_file:
        encoded_image3 = base64.b64encode(image_file.read()).decode("utf-8")
    image_file_path = "3.png"

    with open(image_file_path, "rb") as image_file:
        encoded_image4 = base64.b64encode(image_file.read()).decode("utf-8")
    judge_message = [
    SystemMessage("You are the judge for deciding the logo of an ML club, the name of the club is scale, rate each image on the criterias: clarity, relavance, creativity, simplicity. You have to also choose a clear winner. Give your output such that it can be printed nicely by the default python print function"),
    HumanMessage(
        content=[
            {
                "type": "image_url",
                "image_url": f"data:image/png;base64,{encoded_image1}",
            },
            {
                "type": "image_url",
                f"image_url": f"data:image/png;base64,{encoded_image2}",
            },
            {
                "type": "image_url",
                "image_url": f"data:image/png;base64,{encoded_image3}",
            },
            {
                "type": "image_url",
                "image_url": f"data:image/png;base64,{encoded_image4}",
            },
        ]
    )
    ]
    result = model.invoke(judge_message)
    print(result.content)
    
chain = (
    prompt_template
    | model
    | StrOutputParser()
    | RunnableLambda(lambda x: eval_and_return(x))
    | RunnableParallel(
        branches={
            "1": RunnableLambda(lambda prompts: generate_image(prompts)),
            "2": RunnableLambda(
                lambda prompts: image_model.invoke(
                    [{"role": "user", "content": prompts[1]}],
                    generation_config=dict(response_modalities=["TEXT", "IMAGE"]),
                )
            ),
            "3": RunnableLambda(
                lambda prompts: image_model.invoke(
                    [{"role": "user", "content": prompts[2]}],
                    generation_config=dict(response_modalities=["TEXT", "IMAGE"]),
                )
            ),
            "4": RunnableLambda(
                lambda prompts: image_model.invoke(
                    [{"role": "user", "content": prompts[3]}],
                    generation_config=dict(response_modalities=["TEXT", "IMAGE"]),
                )
            ),
        }
    )
    | RunnableLambda(lambda x: process_images(x["branches"]))
    | RunnableLambda(lambda _: invoke_judge())
)

result = chain.invoke({})




