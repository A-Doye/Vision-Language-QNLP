# Extract a binary subset from the SVO probes dataset (https://github.com/google-deepmind/svo_probes)
# For the experiment, we seek two sets: Sports and Cooking
# Once extracted, the set is further cleaned to remove broken image URLs

import pandas as pd
import os
import re

from icrawler.builtin import GoogleImageCrawler
from PIL import Image

def webImgScraper(df, image_directory, scrape_count=5, cutoff=0):
    """
    Scrapes relevant images, using the sentence as the search term
    """
    
    # Credit to Marijn for this function to capture URLs (06/05/23) accessed [06/02/25] https://stackoverflow.com/questions/76189631/how-to-get-image-source-from-icrawler
    def get_url(log_input):
        # re-print captured log message
        print("INFO - downloader -", log_input.getMessage())
        # extract url
        res = re.search(r"image #\d+\t(.*)", log_input.getMessage())
        if res:
            # add extracted url to list
            query_urls.append(res.group(1))

    
    missing_image_index = []
    used_urls = []

    for index, row in df.iterrows():
        query_urls = []

        # Scrape a 5 images and place it in a tmp directory
        google_crawler = GoogleImageCrawler(storage={'root_dir': r'./data/tmp'})
        google_crawler.downloader.logger.addFilter(get_url)
        google_crawler.crawl(keyword = row['sentence'], max_num=scrape_count, filters={'type': 'photo'})

        # Check if the primary image may be used. If not, alternatives may be used
        new_img = None
        img_index = -1
        
        for f in os.listdir('./data/tmp'):
            img_index+=1

            im = Image.open('./data/tmp/'+f)

            # Check to see if the image has already been used
            if query_urls[img_index] in used_urls: 
                im.close()
                continue
            
            # Try to load the image. If it is not possible, something is wrong so we discard it
            try:
                px = im.load()
                im.close()
                new_img = f
                break
            except:
                im.close()

        # Record if no image was able to be found
        if new_img == None:
            missing_image_index.append(index)
            used_urls.append('')
            print(f">>> Warning: Could not find image for index {index}, '{row['sentence']}'")

            # Clear tmp folder of extra files
            for f in os.listdir('./data/tmp/'):
                os.remove('./data/tmp/'+f)

            continue

        # Attempt to extract its filetype. Sometimes downloads don't perform well, so a catch block ensures the loop can continue to function in this case
        try:
            img_extension = new_img.split('.')[1]
        except:
            missing_image_index.append(index)
            used_urls.append('')
            print(f">>> Warning: Could not extension for image index {index}, '{row['sentence']}'")
            
            # Clear tmp folder of extra files
            for f in os.listdir('./data/tmp/'):
                os.remove('./data/tmp/'+f)

            continue

        # Move image and rename to unique index
        os.rename(f'./data/tmp/{new_img}', f'./data/images/{image_directory}/{index}.{img_extension}')
        print(index, row['sentence'])

        # Clear tmp folder of extra files
        for f in os.listdir('./data/tmp/'):
            os.remove('./data/tmp/'+f)

        # Record URL of the image used
        used_urls.append(query_urls[img_index])

        if cutoff > 0 and index >= cutoff:
            break

    if missing_image_index != []: print(f">>> Warning: The following indexes are missing images '{missing_image_index}'")

    return used_urls, missing_image_index


# Read CSV in pandas dataframe
csv_filepath = "./svo_probes.csv"
df = pd.read_csv(csv_filepath)

# Remove rows with empty neg_triplet values
df = df[~df['neg_triplet'].str.contains('\[\]')]

# Remove rows with duplicate sentences
df = df.drop_duplicates(['sentence'])

# Remove old URLs
del df['pos_url']
del df['neg_url']

# Create separate dataframes for sports and cooking, preserving rows that contain one or more matches with the terms array
sports_terms = ['football', 'tennis', 'cricket', 'player', 'game', 'soccer', 'team']
cooking_terms = ['cutting board', 'vegetable', 'meal', 'kitchen', 'food', 'meat', 'chef']

sports_df = df[list(map(lambda sentence: any(term in sentence for term in sports_terms), df['sentence']))]
cooking_df = df[list(map(lambda sentence: any(term in sentence for term in cooking_terms), df['sentence']))]

sports_df.reset_index(drop=True, inplace=True)
cooking_df.reset_index(drop=True, inplace=True)

# Shorten sports frame so that both sets are of equal size
sports_df = sports_df[:cooking_df.shape[0]]

# Scrape for images
# A limitation here is that the code must be ran twice, once for each set
sports = False
if sports:
    used_urls, missing_indexes = webImgScraper(sports_df, 'sports')
    sports_df['updated_urls'] = used_urls

    sports_df[['sentence','pos_triplet','neg_triplet','updated_urls']].to_csv('./data/sports.csv', encoding='utf-8', index=False)

else:
    used_urls, missing_indexes = webImgScraper(cooking_df, 'cooking', scrape_count=10)
    cooking_df['updated_urls'] = used_urls
    cooking_df[['sentence','pos_triplet','neg_triplet','updated_urls']].to_csv('./data/cooking.csv', encoding='utf-8', index=False)
