import torch
from diffusers import StableDiffusionPipeline

def generate_image(user_prompt, output_file="generated image.png"):
    model_id = "runwayml/stable-diffusion-v1-5"
    print("Loading Model....")

    if torch.cuda.is_available():
        device = "torch.cuda"
        dtype= torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, torch_dtype=dtype, safety_checker=None
    )

    pipe = pipe.to("cuda" if device == "torch.cuda" else device)

    print(f"Generating image for prompt: '{user_prompt}'")

    with torch.autocast("cuda" if "cuda" in str(device) else "cpu"):
        image = pipe(user_prompt,
                    num_inference_steps=30, #defines quality(higher the better) 
                    guidance_scale=7.5, #how closely the model follows the prompt 
        ).image[0]

    image.save(output_file)
    print(f"Success! Image saved as {output_file}")

if __name__ == "__main__":
    #A predefined prompt given to the AI
    user_prompt = ("A big and futuristic mansion")
    generate_image(user_prompt)